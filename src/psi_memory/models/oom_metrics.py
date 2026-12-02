"""Rare-event metrics for OOM early warning (docs/PREREGISTRATION.md).

Event level (primary):
  alarm episode   consecutive windows with score >= tau; alarms separated by
                  <= merge_gap_s are merged
  detection       event e is detected if an episode STARTS in
                  [e - H, e - min_lead_s]
  lead time       e - start of the detecting episode
  false alarm     an episode with no event in (start, start + H]
  FA/h            false alarms per monitored hour (window count x interval)
An event is *evaluable* if some window ends inside [e - H, e - min_lead_s];
non-evaluable events (too early in a run) are reported, not scored.

Window level (secondary): PR-AUC, ROC-AUC, precision/recall/F1 at tau,
Brier score and ECE (probabilistic models only).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

import os

# Sensitivity analyses override these through the environment (Day 11).
MERGE_GAP_S = float(os.environ.get("PSI_MERGE_GAP_S", "3.0"))
MIN_LEAD_S = float(os.environ.get("PSI_MIN_LEAD_S", "5.0"))
FA_BUDGET_PER_H = 2.0


@dataclass
class RunCounts:
    run_id: str
    events: int          # evaluable events
    detected: int
    false_alarms: int
    hours: float
    lead_times: list[float]
    non_evaluable: int


def episodes(t: np.ndarray, alarm: np.ndarray, merge_gap_s: float = MERGE_GAP_S
             ) -> list[tuple[float, float]]:
    """[(start, end)] of alarm episodes in one run (t sorted ascending)."""
    out: list[list[float]] = []
    for ti in t[alarm]:
        if out and ti - out[-1][1] <= merge_gap_s:
            out[-1][1] = ti
        else:
            out.append([ti, ti])
    return [(s, e) for s, e in out]


DETECTION_RULES = ("strict", "overlap")


def run_counts(run_id: str, t: np.ndarray, score: np.ndarray, events: list[float],
               tau: float, horizon_s: float, interval_s: float = 1.0,
               min_lead_s: float = MIN_LEAD_S, merge_gap_s: float = MERGE_GAP_S,
               rule: str = "strict") -> RunCounts:
    """Per-run event counts under a detection rule.

    strict (pre-registered): an episode must START in [e - H, e - min_lead];
        an episode is false if no event lies in (start, start + H].
    overlap (deviation D37): e is detected if any alarm is active in
        [e - H, e - min_lead] (lead = e - start of that episode); an episode
        is false if no event lies in (start, end + H].
    """
    order = np.argsort(t)
    t, score = np.asarray(t, float)[order], np.asarray(score, float)[order]
    alarm = score >= tau
    eps = episodes(t, alarm, merge_gap_s)
    starts = np.array([s for s, _ in eps])
    events_arr = np.sort(np.asarray(events, dtype=float))
    n_events = detected = non_evaluable = 0
    leads = []
    for e in events_arr:
        lo, hi = e - horizon_s, e - min_lead_s
        in_window = (t >= lo) & (t <= hi)
        if not np.any(in_window):
            non_evaluable += 1
            continue
        n_events += 1
        if rule == "strict":
            hits = starts[(starts >= lo) & (starts <= hi)] if starts.size else starts
            if hits.size:
                detected += 1
                leads.append(float(e - hits.min()))
        else:
            if np.any(alarm & in_window):
                first = t[alarm & in_window].min()
                start = max(s for s, end in eps if s <= first <= end)
                detected += 1
                leads.append(float(e - start))
    false_alarms = 0
    for s, end in eps:
        reach = s + horizon_s if rule == "strict" else end + horizon_s
        if not np.any((events_arr > s) & (events_arr <= reach)):
            false_alarms += 1
    return RunCounts(run_id, n_events, detected, false_alarms,
                     len(t) * interval_s / 3600.0, leads, non_evaluable)


def aggregate(counts: list[RunCounts]) -> dict:
    events = sum(c.events for c in counts)
    detected = sum(c.detected for c in counts)
    hours = sum(c.hours for c in counts)
    fas = sum(c.false_alarms for c in counts)
    leads = [x for c in counts for x in c.lead_times]
    return {
        "events": events, "detected": detected,
        "recall": detected / events if events else float("nan"),
        "false_alarms": fas, "hours": hours,
        "fa_per_h": fas / hours if hours else float("nan"),
        "lead_median_s": float(np.median(leads)) if leads else float("nan"),
        "lead_p25_s": float(np.percentile(leads, 25)) if leads else float("nan"),
        "non_evaluable_events": sum(c.non_evaluable for c in counts),
    }


def event_level(groups: list[tuple[str, np.ndarray, np.ndarray, list[float]]],
                tau: float, horizon_s: float, rule: str = "strict"
                ) -> tuple[dict, list[RunCounts]]:
    """groups: [(run_id, t, score, events)] -> (aggregate, per-run counts)."""
    counts = [run_counts(r, t, s, e, tau, horizon_s, rule=rule) for r, t, s, e in groups]
    return aggregate(counts), counts


def select_threshold(groups, horizon_s: float, budget_per_h: float = FA_BUDGET_PER_H,
                     n_candidates: int = 200, rule: str = "strict") -> float:
    """Threshold with the best recall whose FA/h on these groups is <= budget
    (ties -> the highest such threshold)."""
    scores = np.concatenate([s for _, _, s, _ in groups]) if groups else np.array([])
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return float("inf")
    candidates = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, n_candidates)))
    best, best_recall = float("inf"), -1.0
    for tau in sorted(candidates, reverse=True):
        summary, _ = event_level(groups, tau, horizon_s, rule)
        recall = summary["recall"] if np.isfinite(summary["recall"]) else 0.0
        if summary["fa_per_h"] <= budget_per_h and recall > best_recall:
            best, best_recall = float(tau), recall
    return best


def detection_curve(groups, horizon_s: float, n_points: int = 40,
                    rule: str = "strict") -> list[dict]:
    scores = np.concatenate([s for _, _, s, _ in groups])
    finite = scores[np.isfinite(scores)]
    points = []
    for tau in np.unique(np.quantile(finite, np.linspace(0.5, 1.0, n_points))):
        summary, _ = event_level(groups, float(tau), horizon_s, rule)
        points.append({"tau": float(tau), "recall": summary["recall"],
                       "fa_per_h": summary["fa_per_h"]})
    return points


def window_level(y: np.ndarray, score: np.ndarray, tau: float,
                 probabilistic: bool = True) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    mask = y >= 0
    y, score = y[mask].astype(int), np.asarray(score, float)[mask]
    out = {"n": int(len(y)), "positives": int(y.sum())}
    if y.min(initial=0) == y.max(initial=0):
        out.update(pr_auc=float("nan"), roc_auc=float("nan"))
    else:
        finite = np.nan_to_num(score, neginf=-1e12, posinf=1e12)
        out["pr_auc"] = float(average_precision_score(y, finite))
        out["roc_auc"] = float(roc_auc_score(y, finite))
    pred = score >= tau
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), \
        int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    out.update(precision=precision, recall=recall,
               f1=(2 * precision * recall / (precision + recall)
                   if tp and precision + recall else 0.0))
    if probabilistic:
        p = np.clip(score, 0.0, 1.0)
        out["brier"] = float(np.mean((p - y) ** 2))
        out["ece"] = expected_calibration_error(y, p)
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    mask = y >= 0
    y, p = y[mask], np.clip(p[mask], 0, 1)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return [{"bin": b, "n": int((bins == b).sum()),
             "mean_p": float(p[bins == b].mean()), "frac_pos": float(y[bins == b].mean())}
            for b in range(n_bins) if (bins == b).any()]


def paired_bootstrap(counts_a: list[list[RunCounts]], counts_b: list[list[RunCounts]],
                     n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Delta = recall(B) - recall(A) and FA/h(B) - FA/h(A), paired by run.

    counts_x[k] holds the per-run counts of replicate k (partition x seed) for
    model x; A and B must list the same runs in the same order. The same run
    is usually evaluated in several replicates (grouped partitions overlap),
    so this is a *cluster* bootstrap over unique runs: a resampled run
    contributes all of its replicate counts, and replicates never count as
    independent evidence.
    """
    rng = np.random.default_rng(seed)
    per_run: dict[str, np.ndarray] = {}
    for rep_a, rep_b in zip(counts_a, counts_b):
        assert [c.run_id for c in rep_a] == [c.run_id for c in rep_b]
        for a, b in zip(rep_a, rep_b):
            row = np.array([a.events, a.detected, a.false_alarms, a.hours,
                            b.detected, b.false_alarms], dtype=float)
            per_run[a.run_id] = per_run.get(a.run_id, 0) + row
    rows_all = np.array(list(per_run.values())) if per_run else np.zeros((0, 6))

    def stats(rows: np.ndarray) -> tuple[float, float]:
        ev, det_a, fa_a, hrs, det_b, fa_b = rows.sum(axis=0)
        d_recall = (det_b - det_a) / ev if ev else np.nan
        d_fa = (fa_b - fa_a) / hrs if hrs else np.nan
        return d_recall, d_fa

    point = stats(rows_all)
    samples = []
    for _ in range(n_boot):
        samples.append(stats(rows_all[rng.integers(0, len(rows_all), len(rows_all))]))
    samples = np.array(samples)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "delta_recall": float(point[0]),
        "delta_recall_ci": [float(np.nanpercentile(samples[:, 0], lo)),
                            float(np.nanpercentile(samples[:, 0], hi))],
        "delta_fa_per_h": float(point[1]),
        "delta_fa_per_h_ci": [float(np.nanpercentile(samples[:, 1], lo)),
                              float(np.nanpercentile(samples[:, 1], hi))],
        "n_boot": n_boot, "n_runs": len(rows_all),
        "n_events_unique_runs": int(sum(1 for r in rows_all if r[0] > 0)),
    }


def paired_pr_auc_bootstrap(windows_a: list[dict], windows_b: list[dict],
                            n_boot: int = 500, seed: int = 0, alpha: float = 0.05) -> dict:
    """Delta PR-AUC (B - A), cluster bootstrap over unique runs.

    windows_x[k] = {"run_id": [...], "y": [...], "score": [...]} for replicate
    k; A and B share rows. PR-AUC is computed per replicate and averaged.
    """
    from sklearn.metrics import average_precision_score

    reps = []
    for wa, wb in zip(windows_a, windows_b):
        runs = np.asarray(wa["run_id"])
        reps.append((runs, np.asarray(wa["y"]), np.asarray(wa["score"]),
                     np.asarray(wb["score"])))
    unique = sorted({r for runs, *_ in reps for r in runs})
    rep_rows = [[np.flatnonzero(runs == r) for r in unique] for runs, *_ in reps]

    def delta(weights: np.ndarray) -> float:
        diffs = []
        for (runs, y, sa, sb), rows in zip(reps, rep_rows):
            idx = np.concatenate([np.repeat(rows[i], int(w)) for i, w in enumerate(weights)
                                  if w and len(rows[i])] or [np.empty(0, int)])
            if idx.size == 0 or y[idx].min() == y[idx].max():
                continue
            diffs.append(average_precision_score(y[idx], sb[idx])
                         - average_precision_score(y[idx], sa[idx]))
        return float(np.mean(diffs)) if diffs else np.nan

    point = delta(np.ones(len(unique)))
    rng = np.random.default_rng(seed)
    samples = np.array([delta(np.bincount(rng.integers(0, len(unique), len(unique)),
                                          minlength=len(unique))) for _ in range(n_boot)])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"delta_pr_auc": point,
            "delta_pr_auc_ci": [float(np.nanpercentile(samples, lo)),
                                float(np.nanpercentile(samples, hi))],
            "n_runs": len(unique), "n_boot": n_boot}


def verdict(ci: list[float]) -> str:
    """Pre-registered decision rule on the Delta-recall CI."""
    if ci[0] > 0:
        return "PSI adds predictive information"
    if ci[1] < 0:
        return "PSI hurts"
    return "no evidence of benefit"


def counts_to_dict(counts: list[RunCounts]) -> list[dict]:
    return [asdict(c) for c in counts]


def counts_from_dict(rows: list[dict]) -> list[RunCounts]:
    return [RunCounts(**row) for row in rows]
