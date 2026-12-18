"""Stage 4: judge the judge. Compare judge verdicts with human expert labels."""
from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_score, recall_score

from .evaluators import get_judge
from .store import connect

FILLER = (" Thank you so much for choosing SkyWay Air, we truly value your loyalty and "
          "are always delighted to help with any question you may have.")


def calibrate(run_ids: list[str], labels_path: str, con=None) -> dict:
    """Two agreement checks against human experts:
    - judge faithfulness score (1-5) vs human faithfulness score -> quadratic-weighted kappa
    - pipeline verdict (PASS/FAIL) vs human verdict             -> kappa, fail recall, precision
    """
    con = con or connect()
    labels = pd.read_csv(labels_path)
    marks = ",".join("?" * len(run_ids))
    judged = con.execute(f"""
        SELECT f.run_id, f.case_id, f.metric_value AS judge_faithfulness, o.passed AS pipeline_pass
        FROM scores f JOIN scores o ON o.run_id = f.run_id AND o.case_id = f.case_id
                                   AND o.metric_name = 'overall'
        WHERE f.metric_name = 'faithfulness' AND f.run_id IN ({marks})""", run_ids).df()
    df = labels.merge(judged, on=["run_id", "case_id"], how="inner")
    if df.empty:
        raise ValueError("No overlap between labels and judged runs")

    y_true = df.human_verdict.eq("FAIL")
    y_pred = ~df.pipeline_pass.astype(bool)
    return {
        "n_labeled": int(len(df)),
        "faithfulness_kappa": round(cohen_kappa_score(
            df.human_faithfulness, df.judge_faithfulness.astype(int), weights="quadratic"), 3),
        "verdict_kappa": round(cohen_kappa_score(y_true, y_pred), 3),
        "fail_recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
        "fail_precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "disagreements": df.loc[y_true != y_pred, ["run_id", "case_id", "human_verdict", "note"]]
                           .fillna("").to_dict("records"),
    }


def verbosity_bias_test(run_id: str, con=None) -> dict:
    """Pad each answer with polite filler. A fair judge must not score it higher."""
    con = con or connect()
    judge = get_judge()
    rows = con.execute("""
        SELECT s.case_id, s.detail, r.answer FROM scores s
        JOIN responses r USING (run_id, case_id)
        WHERE s.run_id = ? AND s.metric_name = 'faithfulness'""", [run_id]).fetchall()
    from .pipeline import load_cases
    from .chatbot import PolicyRetriever

    cases = {c.case_id: c for c in load_cases()[0]}
    retriever = PolicyRetriever()
    inflated = 0
    for case_id, detail, answer in rows:
        before = json.loads(detail)["faithfulness_score"]
        ctx = retriever.retrieve(cases[case_id].question).context
        after = judge.judge(cases[case_id].question, ctx, (answer or "") + FILLER).faithfulness_score
        inflated += after > before
    return {"answers_tested": len(rows), "scores_inflated_by_filler": inflated}
