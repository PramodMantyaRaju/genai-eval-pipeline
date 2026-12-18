"""Runtime settings, read from environment variables.

BACKEND=offline  -> no LLM needed (extractive bot + heuristic judge). Runs anywhere.
BACKEND=ollama   -> real open-source LLMs through Ollama's OpenAI-compatible API.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    backend: str = os.getenv("BACKEND", "offline")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "ollama")  # Ollama ignores the key
    bot_model: str = os.getenv("BOT_MODEL", "llama3.1:8b")
    judge_model: str = os.getenv("JUDGE_MODEL", "qwen2.5:14b")  # use a different, stronger model
    db_path: Path = Path(os.getenv("EVAL_DB", ROOT / "eval.duckdb"))
    policies_dir: Path = ROOT / "data" / "policies"
    golden_path: Path = ROOT / "data" / "golden.jsonl"
    reports_dir: Path = ROOT / "reports"


SETTINGS = Settings()
