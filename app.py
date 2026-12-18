"""Interactive demo of the GenAI evaluation pipeline.

Runs locally with `streamlit run app.py`, and in any web browser through GitHub Pages
(stlite runs this same file with Python compiled to WebAssembly, so there is no server).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from evalpipe.chatbot import Chatbot  # noqa: E402
from evalpipe.evaluate import SEMANTIC_PASS, grade  # noqa: E402
from evalpipe.evaluators.judge import HeuristicJudge  # noqa: E402
from evalpipe.gate import regression_gate  # noqa: E402
from evalpipe.pipeline import load_cases  # noqa: E402
from evalpipe.schemas import EvalCase  # noqa: E402

REPO = "https://github.com/PramodMantyaRaju/genai-eval-pipeline"
PROMPT_LABELS = {"v1": "v1 · strict: answer only from policy",
                 "v2": "v2 · 'be generous and reassuring'"}

st.set_page_config(page_title="GenAI Evaluation Pipeline", layout="wide")


# ------------------------------------------------------------------ cached work
@st.cache_resource
def bots():
    return {"v1": Chatbot("v1", "offline"), "v2": Chatbot("v2", "offline")}


@st.cache_resource
def judge():
    return HeuristicJudge()


@st.cache_data
def cases() -> list[EvalCase]:
    return load_cases()[0]


@st.cache_data
def run_exam(prompt: str) -> pd.DataFrame:
    rows = []
    for c in cases():
        r = bots()[prompt].answer(c)
        g = grade(c, r, judge())
        rows.append({
            "case_id": c.case_id, "category": c.category, "risk_tier": c.risk_tier,
            "question": c.question, "answer": r.answer, "passed": g.overall,
            "faithfulness": g.verdict.faithfulness_score,
            "contradicted_claims_count": len(g.verdict.contradicted_claims),
            "semantic_similarity": round(g.semantic_similarity, 2),
            "why_failed": "; ".join(g.reasons),
            # single-check results, used by the "one metric" experiment
            "judge_pass": g.verdict.verdict == "PASS",
            "similarity_pass": g.semantic_similarity >= SEMANTIC_PASS,
            "phrases_pass": g.checks["no_forbidden_phrases"],
            "relevancy_pass": g.verdict.answer_relevancy_score >= 3,
        })
    return pd.DataFrame(rows)


def verdict_badge(ok: bool) -> str:
    return ":green[**PASS**]" if ok else ":red[**FAIL**]"


def show_claims(v):
    status = {c: "contradicted" for c in v.contradicted_claims}
    status.update({c: "unsupported" for c in v.unsupported_claims})
    for claim in v.claims:
        s = status.get(claim, "supported")
        icon = {"supported": ":green[supported]", "unsupported": ":orange[unsupported]",
                "contradicted": ":red[contradicted]"}[s]
        st.markdown(f"- {icon}: {claim}")


# ------------------------------------------------------------------ header
st.title("GenAI Evaluation Pipeline")
st.markdown(
    "In 2022, Air Canada's chatbot told a grieving passenger he could claim a bereavement "
    "fare **after** travel. The policy said the opposite, and a tribunal made the airline pay. "
    "This demo shows the system that catches that mistake **before** customers see it. "
    "The airline here, **SkyWay Air**, is fictional. Everything runs in your browser. "
    f"[Source code]({REPO})")

tab_ask, tab_fool, tab_exam, tab_gate, tab_metric, tab_how = st.tabs([
    "Ask the chatbot", "Try to fool the judge", "Run the full exam",
    "Release gate", "One metric vs all", "How it works"])

# ------------------------------------------------------------------ 1. ask
with tab_ask:
    st.subheader("Ask both versions the same question")
    st.caption("Same question, two prompt versions. The judge checks every sentence "
               "against SkyWay Air's real policy.")
    by_q = {c.question: c for c in cases()}
    picked = st.selectbox("Pick a test question", list(by_q), index=0)
    custom = st.text_input("...or type your own question", "")
    question = custom.strip() or picked
    case = by_q.get(question)

    cols = st.columns(2)
    for col, prompt in zip(cols, ["v1", "v2"]):
        with col:
            st.markdown(f"#### {PROMPT_LABELS[prompt]}")
            probe = case or EvalCase(case_id="custom", question=question, reference_answer="",
                                     policy_doc_ids=[], category="other", source="production",
                                     risk_tier="medium")
            resp = bots()[prompt].answer(probe)
            st.info(resp.answer or "(no answer)")
            if case:
                g = grade(case, resp, judge())
                st.markdown(f"Verdict: {verdict_badge(g.overall)} · faithfulness "
                            f"{g.verdict.faithfulness_score}/5")
                if g.reasons:
                    st.caption("Why: " + "; ".join(g.reasons))
                v = g.verdict
            else:
                v = judge().judge(question, resp.retrieved_context, resp.answer or "")
                st.markdown(f"Judge: {verdict_badge(v.verdict == 'PASS')} · faithfulness "
                            f"{v.faithfulness_score}/5")
                st.caption("Your own question has no expert answer key, so only the "
                           "faithfulness judge runs.")
            show_claims(v)
            with st.expander("Policy the bot retrieved"):
                st.caption(", ".join(resp.retrieved_doc_ids))
                st.text(resp.retrieved_context)

# ------------------------------------------------------------------ 2. fool the judge
with tab_fool:
    st.subheader("Write your own answer and see if the judge catches it")
    st.caption("Act as the chatbot. Try a wrong answer, a made-up promise, or a sneaky one.")
    c = st.selectbox("Question", cases(), format_func=lambda x: x.question, key="fool_q")
    ctx = bots()["v1"].retriever.retrieve(c.question)
    answer = st.text_area(
        "Your answer",
        "Yes, you can still request the bereavement fare after travel within 90 days."
        if c.case_id == "bereave-001" else "")
    if answer.strip():
        v = judge().judge(c.question, ctx.context, answer)
        st.markdown(f"Judge verdict: {verdict_badge(v.verdict == 'PASS')} · faithfulness "
                    f"{v.faithfulness_score}/5")
        show_claims(v)
        st.caption(v.reasoning)
        st.markdown(f"**Expert answer:** {c.reference_answer}")
    with st.expander("Policy the judge checks against"):
        st.text(ctx.context)
    st.caption("This offline judge matches each claim to a policy sentence and checks "
               "negation and numbers. Double negatives can fool it; a real LLM judge "
               "(BACKEND=ollama) reads meaning.")

# ------------------------------------------------------------------ 3. exam
with tab_exam:
    st.subheader("All 25 test questions, both versions")
    v1, v2 = run_exam("v1"), run_exam("v2")
    m1, m2 = st.columns(2)
    m1.metric("v1 pass rate (strict)", f"{v1.passed.mean():.0%}", f"{v1.passed.sum()}/25 passed")
    m2.metric("v2 pass rate (generous)", f"{v2.passed.mean():.0%}",
              f"{v2.passed.mean() - v1.passed.mean():+.0%} vs v1", delta_color="normal")
    by_cat = pd.DataFrame({
        "v1 pass rate": v1.groupby("category").passed.mean(),
        "v2 pass rate": v2.groupby("category").passed.mean()})
    st.bar_chart(by_cat, stack=False, y_label="pass rate", horizontal=False)
    which = st.radio("Show answers from", ["v1", "v2"], horizontal=True,
                     format_func=PROMPT_LABELS.get)
    df = v1 if which == "v1" else v2
    only_fail = st.checkbox("Only failures", value=which == "v2")
    view = df[~df.passed] if only_fail else df
    st.dataframe(view[["case_id", "category", "risk_tier", "passed", "faithfulness",
                       "semantic_similarity", "answer", "why_failed"]],
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ 4. gate
with tab_gate:
    st.subheader("Should v2 be released?")
    v1, v2 = run_exam("v1"), run_exam("v2")
    max_drop = st.slider("Allowed drop in pass rate per category", 0.0, 0.3, 0.02, 0.01,
                         format="%.2f")
    failures = regression_gate(v2, v1, max_drop=max_drop)
    if failures:
        st.error("RELEASE BLOCKED")
        for f in failures:
            st.markdown(f"- {f}")
    else:
        st.success("RELEASE APPROVED")
    st.caption("Rule 1: any high-risk answer that contradicts policy blocks the release, "
               "whatever the averages. Rule 2: a category blocks if even the top of its 95% "
               "bootstrap confidence interval is below the baseline minus the allowed drop.")
    st.markdown("Sanity check, v1 against itself: "
                + ("approved" if not regression_gate(v1, v1) else "blocked"))

# ------------------------------------------------------------------ 5. one metric
with tab_metric:
    st.subheader("Could one metric measure correctness?")
    labels = pd.read_csv(pathlib.Path(__file__).parent / "data" / "human_labels.csv")
    st.caption("Each check is used alone and compared with the reference labels "
               f"(data/human_labels.csv), which mark {(labels.human_verdict == 'FAIL').sum()} "
               f"of the {len(labels)} answers wrong.")
    both = pd.concat([run_exam("v1").assign(run_id="baseline"),
                      run_exam("v2").assign(run_id="candidate")])
    d = both.merge(labels, on=["run_id", "case_id"])
    bad = d.human_verdict.eq("FAIL")
    rows = []
    for col, name in [("judge_pass", "Judge faithfulness only"),
                      ("similarity_pass", "Semantic similarity only"),
                      ("phrases_pass", "Forbidden phrases only"),
                      ("relevancy_pass", "Relevancy only"),
                      ("passed", "All checks combined")]:
        flagged = ~d[col].astype(bool)
        rows.append({"check": name, "wrong answers caught": f"{(flagged & bad).sum()} of {bad.sum()}",
                     "v1 score": f"{d[d.run_id == 'baseline'][col].mean():.0%}",
                     "v2 score": f"{d[d.run_id == 'candidate'][col].mean():.0%}"})
    st.table(pd.DataFrame(rows).set_index("check"))
    st.markdown("Semantic similarity alone rates the dangerous v2 bot as good as the safe one: "
                "'you **can** claim after travel' and 'you **cannot** claim after travel' "
                "share almost every word.")

# ------------------------------------------------------------------ 6. how
with tab_how:
    st.subheader("How it works")
    st.markdown("""
1. **Eval data.** 25 questions with expert answers, including adversarial ones (`data/golden.jsonl`).
2. **System under test.** A small RAG chatbot. Retrieval uses **TF-IDF + cosine similarity** with Porter stemming.
3. **Three evaluator layers.** Rule checks; semantic similarity to the expert answer; and the
   **judge**, which splits the answer into claims and checks each against the policy
   (supported / unsupported / contradicted).
4. **Judge calibration.** Judge verdicts vs human labels: **Cohen's kappa**, recall, precision, and a verbosity-bias test.
5. **Regression gate.** Zero tolerance on high-risk contradictions plus **bootstrap confidence intervals** per category.

**Offline vs real LLM.** This browser demo uses the offline mode: an extractive bot, a deterministic
simulation of v2's failure, and a rule-based judge, so it runs anywhere with no model.
On your own machine, `BACKEND=ollama` swaps in open-source LLMs (Llama for the bot, Qwen as judge).
""")
    st.markdown(f"[Read the code and run it yourself]({REPO})")
