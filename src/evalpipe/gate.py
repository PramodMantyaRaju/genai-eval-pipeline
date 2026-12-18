"""Stage 5: the regression gate. Exit code 1 blocks the release in CI."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .store import connect


def bootstrap_ci(values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return v.mean(), np.quantile(means, alpha / 2), np.quantile(means, 1 - alpha / 2)


def load_overall(run_id: str, con=None) -> pd.DataFrame:
    con = con or connect()
    return con.execute("""
        SELECT o.case_id, o.category, o.risk_tier, o.passed,
               c.metric_value AS contradicted_claims_count
        FROM scores o
        JOIN scores c ON c.run_id = o.run_id AND c.case_id = o.case_id
                     AND c.metric_name = 'contradicted_claims'
        WHERE o.run_id = ? AND o.metric_name = 'overall'
        ORDER BY o.case_id""", [run_id]).df()


def regression_gate(candidate: pd.DataFrame, baseline: pd.DataFrame,
                    max_drop: float = 0.02) -> list[str]:
    if candidate.empty:
        return ["candidate run has no scores"]
    failures = []

    # Rule 1: zero tolerance on high-risk answers that contradict policy
    bad = candidate[(candidate.risk_tier == "high") & (candidate.contradicted_claims_count > 0)]
    if len(bad):
        failures.append(f"{len(bad)} high-risk answers contradict policy: "
                        + ", ".join(bad.case_id.head(8)))

    # Rule 2: per-category statistical regression vs the baseline
    for category, cand in candidate.groupby("category"):
        base = baseline[baseline.category == category]
        if base.empty:
            continue
        mean, lo, hi = bootstrap_ci(cand.passed)
        if hi < base.passed.mean() - max_drop:
            failures.append(f"{category}: pass rate {mean:.0%} (95% CI {lo:.0%}-{hi:.0%}) "
                            f"vs baseline {base.passed.mean():.0%}")
    return failures
