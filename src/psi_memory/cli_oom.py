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


def _print_summary(summary: dict) -> None:
    print(f"\n== {summary['experiment']} ==   strict = pre-registered | overlap = D37")
    print(f"{'model':<11}{'fs':<4}{'H':>4}{'events':>7}{'rec':>7}{'FA/h':>6}"
          f"{'rec_ov':>8}{'FA/h_ov':>8}{'lead_ov':>8}{'PR-AUC':>8}{'ECE':>7}")
    for row in summary["table"]:
        print(f"{row['model']:<11}{row['feature_set']:<4}{row['horizon']:>4}"
              f"{row['eval_events']:>7}{row['eval_recall']:>7.3f}{row['eval_fa_per_h']:>6.2f}"
              f"{row['eval_recall_overlap']:>8.3f}{row['eval_fa_per_h_overlap']:>8.2f}"
              f"{row['eval_lead_median_s_overlap']:>8.1f}{row['eval_pr_auc_mean']:>8.3f}"
              f"{row['eval_ece_mean']:>7.3f}")
    sweep = summary.get("budget_sweep", [])
    if sweep:
        print("budget sweep (overlap rule; recall @ FA budget per hour):")
        for key in sorted({(r["model"], r["feature_set"], r["horizon"]) for r in sweep}):
            cells = [r for r in sweep if (r["model"], r["feature_set"], r["horizon"]) == key]
            text = "  ".join(f"{r['budget_per_h']:g}/h:{r['recall']:.2f}({r['fa_per_h']:.1f})"
                             for r in cells)
            print(f"  {key[0]:<10} {key[1]:<3} H={key[2]:<3} {text}")
    for comp in summary.get("pr_auc_comparisons", []):
        lo, hi = comp["delta_pr_auc_ci"]
        print(f"  {comp['model']:<6} H={comp['horizon']:<3} d_PR-AUC(CP-C) = "
              f"{comp['delta_pr_auc']:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {comp['verdict']}")
    sweep = summary.get("budget_sweep", [])
    if sweep:
        print("budget sweep (overlap rule; recall @ FA budget per hour):")
        for key in sorted({(r["model"], r["feature_set"], r["horizon"]) for r in sweep}):
            cells = [r for r in sweep if (r["model"], r["feature_set"], r["horizon"]) == key]
            text = "  ".join(f"{r['budget_per_h']:g}/h:{r['recall']:.2f}({r['fa_per_h']:.1f})"
                             for r in cells)
            print(f"  {key[0]:<10} {key[1]:<3} H={key[2]:<3} {text}")
    for comp in summary.get("pr_auc_comparisons", []):
        lo, hi = comp["delta_pr_auc_ci"]
        print(f"  {comp['model']:<6} H={comp['horizon']:<3} d_PR-AUC(CP-C) = "
              f"{comp['delta_pr_auc']:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {comp['verdict']}")
    for comp in summary["comparisons"]:
        lo, hi = comp["delta_recall_ci"]
        print(f"  {comp['model']:<6} H={comp['horizon']:<3} {comp['scope']:<9} "
              f"{comp['rule']:<8}"
              f"d_recall({comp['treatment']}-{comp['baseline']}) = "
              f"{comp['delta_recall']:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"d_FA/h = {comp['delta_fa_per_h']:+.2f}  -> {comp['verdict']}")


def main_oom_ablate(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="psi-oom-ablate",
        description="Run one OOM-warning experiment (models x feature sets x horizons).",
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scheme", default="standard")
    parser.add_argument("--models", nargs="+", default=["ttl_rule", "xgb"])
    parser.add_argument("--feature-sets", nargs="+", default=["C", "CP"])
    parser.add_argument("--horizons", nargs="+", type=int, default=[30])
    parser.add_argument("--partitions", nargs="+", type=int, default=[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument("--include-test", action="store_true",
                        help="evaluate the test split (final evaluation only)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    setup_logging()

    from psi_memory.models.oom_ablation import run_experiment, summarize

    spec = {"name": f"ablate_{args.scheme}", "scheme": args.scheme, "models": args.models,
            "feature_sets": args.feature_sets, "horizons": args.horizons,
            "partitions": args.partitions, "seeds": args.seeds,
            "normalized": args.normalized}
    out = args.out or Path("artifacts/metrics/oom") / (
        f"ablate_{args.dataset.name}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    report = run_experiment(args.dataset, spec, out, include_test=args.include_test)
    summary = summarize(report)
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
    _print_summary(summary)
    return 0


def main_oom_experiment(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="psi-oom-experiment",
        description="Run the v2 experiment suite (configs/models_oom.yaml).",
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--suite", type=Path, default=Path("configs/models_oom.yaml"))
    parser.add_argument("--only", nargs="*", help="experiment names to run")
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/metrics/oom"))
    parser.add_argument("--tag", default="")
    parser.add_argument("--partitions", nargs="+", type=int,
                        help="run only these partitions (writes <name>_p<k>_<split>.json "
                             "shards; combine them with --merge)")
    parser.add_argument("--merge", action="store_true",
                        help="merge partition shards into one report and summarize")
    args = parser.parse_args(argv)
    setup_logging()

    import yaml

    from psi_memory.models.oom_ablation import run_experiment, summarize

    suite = yaml.safe_load(args.suite.read_text(encoding="utf-8"))
    split = "test" if args.include_test else "val"
    for name, spec in suite["experiments"].items():
        if args.only and name not in args.only:
            continue
        spec = {"name": name, "fa_budget_per_h": suite.get("fa_budget_per_h", 2.0), **spec}
        out = args.out_dir / f"{name}{args.tag}_{split}.json"
        if args.merge:
            shards = sorted(args.out_dir.glob(f"{name}{args.tag}_p*_{split}.json"))
            if not shards:
                print(f"{name}: no shards to merge")
                continue
            parts = [json.loads(s.read_text(encoding="utf-8")) for s in shards]
            report = {**parts[0], "results": [r for p in parts for r in p["results"]],
                      "runtime_s": sum(p["runtime_s"] for p in parts),
                      "shards": [s.name for s in shards]}
            out.write_text(json.dumps(report, default=float), encoding="utf-8")
        elif args.partitions:
            spec["partitions"] = args.partitions
            shard = args.out_dir / (f"{name}{args.tag}_p"
                                    f"{'-'.join(map(str, args.partitions))}_{split}.json")
            run_experiment(args.dataset, spec, shard, include_test=args.include_test)
            continue
        else:
            report = run_experiment(args.dataset, spec, out, include_test=args.include_test)
        summary = summarize(report)
        out.with_name(out.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
        _print_summary(summary)
    return 0


def main_oom_closed_loop(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="psi-oom-closed-loop",
        description="E6: live OOM-prevention sessions for every policy.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/controller_oom.yaml"))
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/controller/oom_e6"))
    parser.add_argument("--metrics", type=Path,
                        default=Path("artifacts/metrics/oom/E6_closed_loop.json"))
    parser.add_argument("--export-only", action="store_true",
                        help="only (re)export policy artifacts")
    args = parser.parse_args(argv)
    setup_logging()

    import yaml

    from psi_memory.evaluation.oom_closed_loop import run_e6
    from psi_memory.models.oom_policy import export_policy
    from psi_memory.workloads.config import _expand_entry

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    policies: dict[str, Path | None] = {}
    for name, policy in cfg["policies"].items():
        if policy.get("artifact") is None:
            policies[name] = None
            continue
        path = Path(policy["artifact"])
        info = export_policy(Path(cfg["dataset"]), policy["model"], policy.get("feature_set", "-"),
                             int(policy.get("horizon", 30)), path,
                             partition=int(policy.get("partition", 0)),
                             normalized=bool(policy.get("normalized", False)),
                             budget_per_h=float(policy.get("budget_per_h", 2.0)))
        print(f"policy {name}: tau={info['tau_high']:.4f} val={info['val_event_summary']}")
        policies[name] = path
    if args.export_only:
        return 0
    specs = []
    for index, entry in enumerate(cfg["scenarios"]):
        specs.extend(_expand_entry(entry, index, int(cfg.get("base_seed", 9000)),
                                   1.0, args.config))
    report = run_e6(specs, policies, cfg.get("controller_config", {}), args.out_root,
                    args.metrics, parallel=int(cfg.get("parallel", 2)))
    for row in report["summary"]:
        print(row)
    return 0
