"""Figures for the v2 OOM study, generated from stored result JSONs only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FS_COLORS = {"U": "#999999", "C": "#1f77b4", "CP": "#d62728", "P": "#2ca02c", "-": "#555555"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def detection_curves(report: dict, out: Path, models=("xgb", "gru", "lr", "rf"),
                     curve_key: str = "curve_overlap") -> None:
    """Event recall vs false alarms/h (H=30), mean over replicates, C vs CP."""
    plt = _plt()
    present = [m for m in models if any(r["model"] == m for r in report["results"])]
    fig, axes = plt.subplots(1, len(present), figsize=(4 * len(present), 3.4), squeeze=False)
    for ax, model in zip(axes[0], present):
        for fs in ("U", "C", "CP", "P"):
            rows = [r for r in report["results"] if r["model"] == model
                    and r["feature_set"] == fs and r["horizon"] == 30 and curve_key in r["eval"]]
            if not rows:
                continue
            grid = np.linspace(0, 20, 41)
            curves = []
            for r in rows:
                pts = sorted((p["fa_per_h"], p["recall"]) for p in r["eval"][curve_key]
                             if np.isfinite(p["fa_per_h"]) and np.isfinite(p["recall"]))
                if len(pts) < 2:
                    continue
                fa, rec = zip(*pts)
                curves.append(np.interp(grid, fa, np.maximum.accumulate(rec)))
            if curves:
                ax.plot(grid, np.mean(curves, axis=0), color=FS_COLORS[fs], label=fs)
        for rule, style in (("ttl_rule", "--"), ("psi_rule", ":"), ("usage_rule", "-.")):
            rows = [r for r in report["results"] if r["model"] == rule and r["horizon"] == 30
                    and curve_key in r["eval"]]
            if rows:
                pts = sorted((p["fa_per_h"], p["recall"]) for p in rows[0]["eval"][curve_key]
                             if np.isfinite(p["fa_per_h"]) and np.isfinite(p["recall"]))
                if len(pts) >= 2:
                    fa, rec = zip(*pts)
                    ax.plot(fa, np.maximum.accumulate(rec), style, color="black", alpha=0.6,
                            label=rule)
        ax.axvline(2.0, color="gray", lw=0.8)
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{model} (H=30 s)")
        ax.set_xlabel("false alarms per hour")
        ax.set_ylabel("event recall (lead >= 5 s)")
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def recall_by_horizon(summary: dict, out: Path, models=("ttl_rule", "psi_rule", "xgb", "gru")) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    rows = [r for r in summary["table"] if r["model"] in models]
    labels = sorted({(r["model"], r["feature_set"]) for r in rows},
                    key=lambda k: (models.index(k[0]), k[1]))
    horizons = sorted({r["horizon"] for r in rows})
    width = 0.8 / max(1, len(labels))
    for i, (model, fs) in enumerate(labels):
        vals = [next((r["eval_recall_overlap"] for r in rows if (r["model"], r["feature_set"],
                     r["horizon"]) == (model, fs, h)), np.nan) for h in horizons]
        ax.bar(np.arange(len(horizons)) + i * width, vals, width,
               color=FS_COLORS.get(fs, "#555"), alpha=0.5 + 0.5 * (i % 2),
               label=f"{model}/{fs}")
    ax.set_xticks(np.arange(len(horizons)) + 0.4 - width / 2)
    ax.set_xticklabels([f"H={h}s" for h in horizons])
    ax.set_ylabel("event recall at <= 2 FA/h (overlap rule)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def lead_time_cdf(report: dict, out: Path, model: str = "xgb",
                  counts_key: str = "counts_overlap") -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for fs in ("C", "CP"):
        for horizon, style in ((10, ":"), (30, "-"), (60, "--")):
            leads = [x for r in report["results"] if r["model"] == model
                     and r["feature_set"] == fs and r["horizon"] == horizon
                     for c in r["eval"][counts_key] for x in c["lead_times"]]
            if leads:
                xs = np.sort(leads)
                ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), style,
                        color=FS_COLORS[fs], label=f"{fs} H={horizon}")
    ax.set_xlabel("warning lead time before OOM (s)")
    ax.set_ylabel("fraction of detected events")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def reliability_diagram(report: dict, out: Path, model: str = "xgb") -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
    for fs in ("C", "CP"):
        bins: dict[int, list] = {}
        for r in report["results"]:
            if r["model"] == model and r["feature_set"] == fs and r["horizon"] == 30:
                for b in r["eval"].get("reliability", []):
                    bins.setdefault(b["bin"], []).append(b)
        xs = [np.average([b["mean_p"] for b in v], weights=[b["n"] for b in v]) for v in bins.values()]
        ys = [np.average([b["frac_pos"] for b in v], weights=[b["n"] for b in v]) for v in bins.values()]
        order = np.argsort(xs)
        ax.plot(np.array(xs)[order], np.array(ys)[order], "o-", color=FS_COLORS[fs], label=fs)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(f"{model} calibration (H=30 s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def delta_forest(summaries: list[dict], out: Path, model: str = "xgb", horizon: int = 30,
                 rules=("strict", "overlap@10/h"), scopes=("all",)) -> None:
    """Delta-recall (CP - C) with 95 % CIs across experiments/scopes."""
    plt = _plt()
    items = []
    for summary in summaries:
        for comp in summary["comparisons"]:
            if (comp["model"] == model and comp["horizon"] == horizon
                    and comp["rule"] in rules and comp["scope"] in scopes):
                items.append((f"{summary['experiment']} [{comp['scope']}, {comp['rule']}]",
                              comp["delta_recall"], comp["delta_recall_ci"]))
    if not items:
        return
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(items) + 1))
    for i, (label, point, (lo, hi)) in enumerate(items):
        ax.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt="o", color="#d62728")
    ax.axvline(0, color="gray")
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([x[0] for x in items], fontsize=8)
    ax.set_xlabel(f"delta event recall, CP - C ({model}, H={horizon}s, 95% CI)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def e6_tradeoff(report: dict, out: Path) -> None:
    plt = _plt()
    rows = report["summary"]
    scenarios = sorted({r["scenario"] for r in rows})
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.5 * len(scenarios), 3.6), squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        for r in rows:
            if r["scenario"] != scenario:
                continue
            ax.scatter(r["extra_mib_s_mean"] or 0, r["oom_events_total"] / r["sessions"],
                       s=60, label=r["policy"])
            ax.annotate(r["policy"], (r["extra_mib_s_mean"] or 0,
                                      r["oom_events_total"] / r["sessions"]), fontsize=7)
        ax.set_title(scenario)
        ax.set_xlabel("extra memory (MiB*s per session)")
        ax.set_ylabel("OOM kills per session")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def budget_sweep_plot(summary: dict, out: Path, horizon: int = 30,
                      models=("usage_rule", "ttl_rule", "psi_rule", "lr", "rf", "xgb", "gru")) -> None:
    """Event recall (overlap rule) at each false-alarm budget, per model/feature set."""
    plt = _plt()
    rows = [r for r in summary.get("budget_sweep", []) if r["horizon"] == horizon]
    if not rows:
        return
    budgets = sorted({r["budget_per_h"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for model in models:
        for fs in ("-", "U", "C", "CP", "P"):
            sel = sorted((r for r in rows if r["model"] == model and r["feature_set"] == fs),
                         key=lambda r: r["budget_per_h"])
            if not sel:
                continue
            style = "--" if fs == "-" else "-"
            ax.plot(budgets, [r["recall"] for r in sel], style, marker="o",
                    color=FS_COLORS.get(fs, "#555"), alpha=0.85 if model == "xgb" else 0.45,
                    label=f"{model}/{fs}" if fs != "-" else model)
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b:g}" for b in budgets])
    ax.set_xlabel("false-alarm budget per hour (threshold chosen out-of-fold)")
    ax.set_ylabel(f"event recall, H={horizon}s")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def make_all(metrics_dir: Path, plots_dir: Path) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for split in ("test", "val"):
        main = metrics_dir / f"E1E2_ablation_horizons_{split}.json"
        if main.exists():
            report = _load(main)
            summary = _load(main.with_name(main.stem + "_summary.json"))
            for fn, name in ((detection_curves, "detection_curves"),
                             (lead_time_cdf, "lead_time_cdf"),
                             (reliability_diagram, "reliability_xgb")):
                path = plots_dir / f"{name}_{split}.png"
                fn(report, path)
                made.append(path)
            path = plots_dir / f"recall_by_horizon_{split}.png"
            recall_by_horizon(summary, path)
            made.append(path)
            path = plots_dir / f"budget_sweep_{split}.png"
            budget_sweep_plot(summary, path)
            made.append(path)
            break
    summaries = [_load(p) for p in sorted(metrics_dir.glob("E*_summary.json"))]
    if summaries:
        path = plots_dir / "delta_recall_forest.png"
        delta_forest(summaries, path)
        made.append(path)
    e6 = metrics_dir / "E6_closed_loop.json"
    if e6.exists():
        path = plots_dir / "e6_tradeoff.png"
        e6_tradeoff(_load(e6), path)
        made.append(path)
    return made
