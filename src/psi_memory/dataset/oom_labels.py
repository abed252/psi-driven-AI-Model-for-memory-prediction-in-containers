"""Multi-horizon OOM labels for sliding windows — the v2 correctness core.

For a window of H samples ending at time t (the window-end sample's time):
  y_h(t) = 1  if a confirmed target OOM event e satisfies t < e <= t + h
  y_h(t) = 0  if no such event and the run was observed through t + h
  y_h(t) = censored (-1) otherwise (run ended without an event before t + h)

Exclusions (whole window, all horizons):
  post_event  t lies in [e, e + cooldown_s) for some event e — post-OOM
              recovery is neither "normal" nor "pre-OOM" behavior;
  gap         a sampling gap > max_gap_factor * interval inside the history.

Unlike the v1 peak-usage windows, positives do NOT need a populated
horizon: the run legitimately ends at the OOM. All times are in the
sampler's monotonic clock (same clock as attribution's event times).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CENSORED = -1


@dataclass(frozen=True)
class OomWindowConfig:
    history_samples: int = 30
    horizons_s: tuple[float, ...] = (10.0, 30.0, 60.0)
    interval_s: float = 1.0
    max_gap_factor: float = 2.5
    cooldown_s: float = 60.0
    stride: int = 1


@dataclass
class OomLabels:
    end_index: np.ndarray            # (n,) index of the window-end sample
    end_mono: np.ndarray             # (n,) window-end time
    y: np.ndarray                    # (n, n_horizons) int8: 1 / 0 / CENSORED
    tte_s: np.ndarray                # (n,) time to next event, NaN if none
    excluded: dict = field(default_factory=dict)


def label_windows(mono: np.ndarray, event_monos: list[float],
                  cfg: OomWindowConfig) -> OomLabels:
    mono = np.asarray(mono, dtype=float)
    events = np.sort(np.asarray(event_monos, dtype=float))
    n, H = len(mono), cfg.history_samples
    max_gap = cfg.max_gap_factor * cfg.interval_s
    gaps = np.diff(mono)
    t_last = mono[-1] if n else 0.0
    excluded = {"post_event": 0, "gap": 0}
    censored = {f"h{int(h)}": 0 for h in cfg.horizons_s}

    ends, ys, ttes = [], [], []
    for end in range(H - 1, n, cfg.stride):
        t = mono[end]
        if events.size and np.any((events <= t) & (t < events + cfg.cooldown_s)):
            excluded["post_event"] += 1
            continue
        history_gaps = gaps[end - H + 1:end]
        if history_gaps.size and history_gaps.max() > max_gap:
            excluded["gap"] += 1
            continue
        future = events[events > t]
        tte = float(future[0] - t) if future.size else float("nan")
        row = []
        for h in cfg.horizons_s:
            if future.size and future[0] <= t + h:
                row.append(1)
            elif t + h <= t_last:
                row.append(0)
            else:
                row.append(CENSORED)
                censored[f"h{int(h)}"] += 1
        ends.append(end)
        ys.append(row)
        ttes.append(tte)

    excluded["censored"] = censored
    return OomLabels(
        end_index=np.asarray(ends, dtype=int),
        end_mono=mono[ends] if ends else np.empty(0),
        y=(np.asarray(ys, dtype=np.int8) if ys
           else np.empty((0, len(cfg.horizons_s)), dtype=np.int8)),
        tte_s=np.asarray(ttes, dtype=float),
        excluded=excluded,
    )
