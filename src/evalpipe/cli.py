"""Command line entry point.

  python -m evalpipe run --run-id baseline --prompt v1
  python -m evalpipe run --run-id candidate --prompt v2
  python -m evalpipe gate --candidate candidate --baseline baseline
  python -m evalpipe calibrate --runs baseline candidate --labels data/human_labels.csv
  python -m evalpipe show --run-id candidate --case bereave-001
  python -m evalpipe demo          # everything above, in order
"""
from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.table import Table

from .calibration import calibrate, verbosity_bias_test
from .config import SETTINGS
from .gate import load_overall, regression_gate
from .pipeline import run_eval
from .store import connect

console = Console(width=110, record=True)


def cmd_run(a) -> int:
    console.rule(f"[bold]Stage 1-3 · run '{a.run_id}' · prompt {a.prompt} · backend {SETTINGS.backend}")
    res = run_eval(a.run_id, a.prompt)
    df = connect().execute("""
        SELECT category, count(*)::INT n, sum(passed::INT)::INT passed
        FROM scores WHERE run_id = ? AND metric_name = 'overall'
        GROUP BY category ORDER BY category""", [a.run_id]).df()
    t = Table("category", "cases", "passed", "pass rate")
    for r in df.itertuples():
        t.add_row(r.category, str(r.n), str(r.passed), f"{r.passed / r.n:.0%}")
    console.print(t)
    console.print(f"dataset version {res['dataset_sha']} · overall pass rate "
                  f"[bold]{res['pass_rate']:.0%}[/] ({res['passed']}/{res['cases']})")
    return 0


def cmd_show(a) -> int:
    row = connect().execute("""
        SELECT r.answer, s.detail FROM responses r JOIN scores s USING (run_id, case_id)
        WHERE r.run_id = ? AND r.case_id = ? AND s.metric_name = 'faithfulness'""",
                            [a.run_id, a.case]).fetchone()
    if not row:
        console.print("not found"); return 1
    console.rule(f"[bold]{a.case} in run '{a.run_id}'")
    console.print(f"[bold]Bot answer:[/] {row[0]}")
    console.print("[bold]Judge verdict:[/]")
    console.print_json(json.dumps(json.loads(row[1])))
    return 0


def cmd_gate(a) -> int:
    console.rule(f"[bold]Stage 5 · regression gate · '{a.candidate}' vs baseline '{a.baseline}'")
    failures = regression_gate(load_overall(a.candidate), load_overall(a.baseline))
    for f in failures:
        console.print(f"[bold red]BLOCKED:[/] {f}")
    console.print("[bold red]RESULT: release blocked[/]" if failures
                  else "[bold green]RESULT: release approved[/]")
    return 1 if failures else 0


def cmd_calibrate(a) -> int:
    console.rule("[bold]Stage 4 · judge calibration against human labels")
    rep = calibrate(a.runs, a.labels)
    for k in ("n_labeled", "faithfulness_kappa", "verdict_kappa", "fail_recall", "fail_precision"):
        console.print(f"{k:>16}: {rep[k]}")
    for d in rep["disagreements"]:
        console.print(f"  [yellow]disagreement[/] {d['run_id']}/{d['case_id']}: human says "
                      f"{d['human_verdict']} ({d['note']})")
    bias = verbosity_bias_test(a.runs[0])
    console.print(f"verbosity bias test: {bias['scores_inflated_by_filler']} of "
                  f"{bias['answers_tested']} scores went UP after adding filler (want 0)")
    ok = rep["faithfulness_kappa"] >= 0.7 and rep["verdict_kappa"] >= 0.7 and rep["fail_recall"] >= 0.9
    console.print("[bold green]Judge is trustworthy enough to gate releases[/]" if ok
                  else "[bold red]Judge NOT calibrated: fix the rubric before trusting it[/]")
    return 0 if ok else 1


def cmd_demo(a) -> int:
    ns = argparse.Namespace
    cmd_run(ns(run_id="baseline", prompt="v1"))
    cmd_run(ns(run_id="candidate", prompt="v2"))
    cmd_show(ns(run_id="baseline", case="bereave-001"))
    cmd_show(ns(run_id="candidate", case="bereave-001"))
    calib = cmd_calibrate(ns(runs=["baseline", "candidate"], labels="data/human_labels.csv"))
    g1 = cmd_gate(ns(candidate="baseline", baseline="baseline"))
    g2 = cmd_gate(ns(candidate="candidate", baseline="baseline"))
    console.rule("[bold]Summary")
    console.print(f"judge calibrated: {calib == 0} · v1 gate: {'PASS' if g1 == 0 else 'BLOCK'} "
                  f"· v2 gate: {'PASS' if g2 == 0 else 'BLOCK'}")
    SETTINGS.reports_dir.mkdir(exist_ok=True)
    console.save_svg(str(SETTINGS.reports_dir / "demo_run.svg"), title="evalpipe demo")
    return 0 if (calib == 0 and g1 == 0 and g2 == 1) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="evalpipe")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--run-id", required=True)
    r.add_argument("--prompt", default="v1", choices=["v1", "v2"]); r.set_defaults(fn=cmd_run)
    s = sub.add_parser("show"); s.add_argument("--run-id", required=True)
    s.add_argument("--case", required=True); s.set_defaults(fn=cmd_show)
    g = sub.add_parser("gate"); g.add_argument("--candidate", required=True)
    g.add_argument("--baseline", required=True); g.set_defaults(fn=cmd_gate)
    c = sub.add_parser("calibrate"); c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--labels", required=True); c.set_defaults(fn=cmd_calibrate)
    d = sub.add_parser("demo"); d.set_defaults(fn=cmd_demo)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
