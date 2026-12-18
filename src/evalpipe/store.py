"""Stage 5 metrics store. DuckDB locally; the same long-format tables map 1:1 to Iceberg/Delta."""
from __future__ import annotations

from .config import SETTINGS

DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY, prompt_version VARCHAR, backend VARCHAR,
    bot_model VARCHAR, judge VARCHAR, dataset_sha VARCHAR, created_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS responses (
    run_id VARCHAR, case_id VARCHAR, answer VARCHAR, retrieved_doc_ids VARCHAR[],
    latency_ms INTEGER, error VARCHAR);
CREATE TABLE IF NOT EXISTS scores (
    run_id VARCHAR, case_id VARCHAR, category VARCHAR, risk_tier VARCHAR,
    metric_name VARCHAR, metric_value DOUBLE, passed BOOLEAN, detail VARCHAR);
"""


def connect(path=None):
    import duckdb  # imported lazily so the browser demo (no DuckDB) can import the package

    con = duckdb.connect(str(path or SETTINGS.db_path))
    con.execute(DDL)
    return con
