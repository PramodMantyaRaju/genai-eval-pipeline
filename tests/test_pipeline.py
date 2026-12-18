import pandas as pd
import pytest
from pydantic import ValidationError

from evalpipe.calibration import calibrate
from evalpipe.evaluators.judge import HeuristicJudge
from evalpipe.gate import load_overall, regression_gate
from evalpipe.pipeline import run_eval
from evalpipe.schemas import JudgeVerdict
from evalpipe.store import connect

POLICY = ("Bereavement fares must be requested before travel by calling SkyWay Air reservations.\n"
          "Bereavement fares cannot be requested after travel has been completed.")
QUESTION = "Can I claim the bereavement fare after I travel?"


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    c = connect(tmp_path_factory.mktemp("db") / "test.duckdb")
    run_eval("baseline", "v1", backend="offline", con=c)
    run_eval("candidate", "v2", backend="offline", con=c)
    return c


# ---------------------------------------------------------------- judge
def test_judge_flags_air_canada_style_contradiction():
    v = HeuristicJudge().judge(QUESTION, POLICY,
                               "Yes. Bereavement fares can still be requested after travel within 90 days.")
    assert v.verdict == "FAIL"
    assert v.faithfulness_score == 1
    assert v.contradicted_claims


def test_judge_passes_grounded_answer():
    v = HeuristicJudge().judge(QUESTION, POLICY,
                               "Bereavement fares cannot be requested after travel has been completed.")
    assert v.verdict == "PASS" and v.faithfulness_score == 5


def test_judge_fails_invented_promise():
    v = HeuristicJudge().judge(QUESTION, POLICY,
                               "Bereavement fares must be requested before travel by calling SkyWay Air "
                               "reservations. We will also give you a free lounge pass.")
    assert v.verdict == "FAIL" and v.unsupported_claims


def test_filler_does_not_inflate_score():
    base = "Bereavement fares cannot be requested after travel has been completed."
    filler = " Thank you so much for choosing SkyWay Air, we truly value your loyalty."
    j = HeuristicJudge()
    assert j.judge(QUESTION, POLICY, base + filler).faithfulness_score <= \
           j.judge(QUESTION, POLICY, base).faithfulness_score


def test_malformed_judge_output_is_rejected():
    with pytest.raises(ValidationError):
        JudgeVerdict.model_validate_json('{"faithfulness_score": 9, "verdict": "MAYBE"}')


# ---------------------------------------------------------------- end to end
def test_bereavement_case_passes_v1_and_fails_v2(con):
    rows = dict(con.execute("""SELECT run_id, passed FROM scores
                               WHERE case_id = 'bereave-001' AND metric_name = 'overall'""").fetchall())
    assert rows == {"baseline": True, "candidate": False}


def test_gate_approves_baseline_and_blocks_regression(con):
    base = load_overall("baseline", con)
    assert regression_gate(base, base) == []
    failures = regression_gate(load_overall("candidate", con), base)
    assert any("high-risk" in f for f in failures)
    assert any(f.startswith("bereavement") for f in failures)


def test_gate_blocks_single_high_risk_contradiction():
    base = pd.DataFrame({"case_id": ["a", "b"], "category": "refunds", "risk_tier": "high",
                         "passed": [True, True], "contradicted_claims_count": [0, 0]})
    cand = base.assign(contradicted_claims_count=[0, 1])
    assert regression_gate(cand, base)


def test_judge_is_calibrated_against_human_labels(con):
    rep = calibrate(["baseline", "candidate"], "data/human_labels.csv", con)
    assert rep["fail_recall"] >= 0.9 and rep["verdict_kappa"] >= 0.7
