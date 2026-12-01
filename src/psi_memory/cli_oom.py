"""Console entry points for the v2 OOM study (see pyproject.toml)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from psi_memory.common.logging import setup_logging

REPORTS_DIR = Path("artifacts/reports")


def main_feasibility(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="psi-feasibility",
        description="Evaluate the E0 feasibility gate over a directory of runs.",
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path,
                        default=REPORTS_DIR / "e0_feasibility.json")
    parser.add_argument("--plots-dir", type=Path,
                        default=Path("artifacts/plots/e0"))
    args = parser.parse_args(argv)
    setup_logging()

    from psi_memory.evaluation.feasibility import feasibility_report

    report = feasibility_report(args.data_dir, args.report, args.plots_dir)
    for check in report["gate"]["checks"]:
        print(f"[{'PASS' if check['passed'] else 'FAIL'}] {check['name']:<26} "
              f"{check['details']}")
    print(f"{'scenario':<12} {'limit/swap':<11} {'class':<9} {'tto_s':>7} "
          f"{'psi_max':>7} {'max_s':>5} victim")
    for run in report["runs"]:
        tto = run["time_to_oom_s"]
        tto_text = "-" if tto is None else str(round(tto))
        print(f"{run['scenario']:<12} {run['memory_limit'] + '/' + run['memory_swap']:<11} "
              f"{run['observed_class']:<9} {tto_text:>7} "
              f"{run['peak_psi_some_avg10']:>7.2f} {run['seconds_with_max_growth']:>5} "
              f"{run['victim_first']}")
    print(f"\nGate: {'PASS' if report['gate']['passed'] else 'FAIL'}  "
          f"report: {args.report}")
    return 0 if report["gate"]["passed"] else 1


def main_build_oom_dataset(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="psi-build-oom-dataset",
        description="Build an OOM-labeled window dataset from v2 application runs.",
    )
    parser.add_argument("--raw-dir", type=Path, action="append", required=True,
                        help="raw run directory (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_oom.yaml"))
    parser.add_argument("--apps", nargs="*", help="restrict to these apps")
    args = parser.parse_args(argv)
    setup_logging()

    import yaml

    from psi_memory.dataset.oom_builder import build_oom_dataset

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.apps:
        config["apps"] = args.apps
    return 0 if build_oom_dataset(args.raw_dir, args.out, config) else 1
