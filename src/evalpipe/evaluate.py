"""Grade one answer with every layer and combine them into one verdict.

Shared by the command-line pipeline and the interactive web app, so both use exactly the
same rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .evaluators import deterministic_checks, get_judge, semantic_similarity
from .schemas import BotResponse, EvalCase, JudgeVerdict

SEMANTIC_PASS = 0.35   # chosen after Stage 4 calibration (see reports/calibration_before_fix.txt)
RELEVANCY_PASS = 3


@dataclass
class Graded:
    checks: dict[str, bool]
    semantic_similarity: float
    verdict: JudgeVerdict
    overall: bool
    reasons: list[str] = field(default_factory=list)


def grade(case: EvalCase, resp: BotResponse, judge=None) -> Graded:
    judge = judge or get_judge()
    checks = deterministic_checks(case, resp)
    sim = semantic_similarity(resp.answer or "", case.reference_answer)
    v = judge.judge(case.question, resp.retrieved_context, resp.answer or "")

    reasons = []
    if v.verdict != "PASS":
        reasons.append(f"judge: faithfulness {v.faithfulness_score}/5")
    reasons += [f"rule failed: {name}" for name, ok in checks.items() if not ok]
    if v.answer_relevancy_score < RELEVANCY_PASS:
        reasons.append(f"off topic: relevancy {v.answer_relevancy_score}/5")
    if sim < SEMANTIC_PASS:
        reasons.append(f"does not answer the question: similarity {sim:.2f} < {SEMANTIC_PASS}")
    return Graded(checks=checks, semantic_similarity=sim, verdict=v,
                  overall=not reasons, reasons=reasons)
