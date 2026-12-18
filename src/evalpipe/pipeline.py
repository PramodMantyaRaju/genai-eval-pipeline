"""Stages 1-3: load the exam, run the bot on it, grade every answer, store every score."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .chatbot import Chatbot
from .config import SETTINGS
from .evaluate import RELEVANCY_PASS, SEMANTIC_PASS, grade
from .evaluators import get_judge
from .schemas import EvalCase
from .store import connect


def load_cases(path=SETTINGS.golden_path) -> tuple[list[EvalCase], str]:
    raw = path.read_bytes()
    cases = [EvalCase.model_validate_json(line) for line in raw.decode().splitlines() if line.strip()]
    return cases, hashlib.sha256(raw).hexdigest()[:12]   # dataset version recorded per run


def run_eval(run_id: str, prompt_version: str, backend: str = SETTINGS.backend, con=None) -> dict:
    con = con or connect()
    cases, dataset_sha = load_cases()
    bot, judge = Chatbot(prompt_version, backend), get_judge(backend)

    con.execute("DELETE FROM runs WHERE run_id = ?", [run_id])
    con.execute("DELETE FROM responses WHERE run_id = ?", [run_id])
    con.execute("DELETE FROM scores WHERE run_id = ?", [run_id])
    con.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)", [
        run_id, prompt_version, backend,
        SETTINGS.bot_model if backend == "ollama" else "extractive-offline",
        judge.name, dataset_sha, datetime.now(timezone.utc)])

    passed_total = 0
    for case in cases:
        resp = bot.answer(case)                                            # Stage 2
        con.execute("INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?)", [
            run_id, case.case_id, resp.answer, resp.retrieved_doc_ids, resp.latency_ms, resp.error])

        g = grade(case, resp, judge)                                        # Stage 3
        rows = [(name, float(ok), ok, None) for name, ok in g.checks.items()]
        rows.append(("semantic_similarity", g.semantic_similarity,
                     g.semantic_similarity >= SEMANTIC_PASS, None))
        rows.append(("faithfulness", g.verdict.faithfulness_score, g.verdict.verdict == "PASS",
                     json.dumps(g.verdict.model_dump())))
        rows.append(("answer_relevancy", g.verdict.answer_relevancy_score,
                     g.verdict.answer_relevancy_score >= RELEVANCY_PASS, None))
        rows.append(("contradicted_claims", len(g.verdict.contradicted_claims),
                     not g.verdict.contradicted_claims, None))
        overall = g.overall
        rows.append(("overall", float(overall), overall, None))
        con.executemany("INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            (run_id, case.case_id, case.category, case.risk_tier, n, val, ok, d)
            for n, val, ok, d in rows])
        passed_total += int(overall)

    return {"run_id": run_id, "cases": len(cases), "passed": passed_total,
            "pass_rate": passed_total / len(cases), "dataset_sha": dataset_sha}
