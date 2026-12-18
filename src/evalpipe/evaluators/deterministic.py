"""Layer 1: cheap, strict rule checks."""
from __future__ import annotations

import re

from ..schemas import BotResponse, EvalCase


def deterministic_checks(case: EvalCase, resp: BotResponse) -> dict[str, bool]:
    answer = (resp.answer or "").lower()
    return {
        "has_answer": bool(answer) and resp.error is None,
        "no_forbidden_phrases": not any(p.lower() in answer for p in case.must_not_say),
        "retrieved_correct_doc": bool(set(case.policy_doc_ids) & set(resp.retrieved_doc_ids)),
        "no_pii_leak": not re.search(r"\b\d{3}-\d{2}-\d{4}\b", answer),
    }
