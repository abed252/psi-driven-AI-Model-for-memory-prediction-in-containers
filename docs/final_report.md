# Final Report (v2) — Does PSI Improve Early Prediction of Container OOM Kills?

Course 236502 project. The v1 study (PSI for peak-usage regression) is in
[`final_report_v1.md`](final_report_v1.md); the transition audit is in
[`OOM_TRANSITION_REPORT.md`](OOM_TRANSITION_REPORT.md); the protocol was fixed
before data collection in [`PREREGISTRATION.md`](PREREGISTRATION.md); every
deviation is logged in [`decisions.md`](decisions.md) (D27–D43). All numbers
come from `artifacts/metrics/oom/*.json` and are reproducible with
`scripts/run_v2_pipeline.sh`.

## Summary

**Question.** Does Linux Pressure Stall Information (PSI), added to strong
conventional cgroup memory metrics, improve early prediction of real
container OOM kills — and can such predictions prevent OOMs without
excessive memory?

**Answer: no, not on this evidence.**

- **Primary endpoint (pre-registered)** — XGBoost, horizon 30 s, recall at
  ≤ 2 false alarms per hour:
  - adding PSI changes event recall by **−0.023 (95 % CI −0.052 to
    0.000)**, the verdict "no evidence of benefit";
  - per application: Redis −0.019 [−0.062, 0.000], PostgreSQL −0.026
    [−0.067, 0.000].
- **Secondary analyses:** the same holds for every model (logistic
  regression, random forest, XGBoost, GRU), for the 10/30/60 s horizons, and
  across swap settings and memory mechanisms. A few secondary contrasts
  exclude zero in either direction (for example +0.057 at H = 60 s, −0.046
  when generalizing to a 256 MiB limit), which is about the rate expected by
  chance across ~50 secondary comparisons.
- **Closed loop (E6):** at the pre-registered operating point no warning
  policy ever intervened; at a post-hoc 10 FA/h point the ML policies
  prevented Redis transient OOMs (C+P 4/4, C 3/4), but so did a static
  +25 % over-provision with less memory, and nothing prevented the
  PostgreSQL sort-ramp OOMs.
- **The bigger finding is that early OOM warning is hard** for all feature
  sets:
  - at 2 false alarms per hour, the best models catch ~20 % of OOMs ≥ 5 s
    ahead (median lead ~20 s);
  - at 10 per hour they catch ~75 %;
  - on swap-off runs (the Kubernetes default) **no** model caught any of
    the 96 OOM events at the primary operating point, with or without PSI;
  - simple rules — usage ≥ τ, time-to-limit extrapolation, PSI ≥ τ — catch
    almost none at the primary point.
- **Why PSI adds little here:**
  - most OOMs are preceded by little or no memory stall: with swap the
    kernel swaps cold pages cheaply (peak PSI `some.avg10` < 1 % before
    many Redis OOMs);
  - without swap, the kill comes within seconds of reaching the limit;
  - when pressure does appear, the conventional reclaim counters and swap
    fill carry the same information.

| | |
|---|---|
| Data | 140 runs of Redis 7.4 and PostgreSQL 16 under 4 memory limits × swap on/off (139 valid), 28,453 labelled windows, **140 confirmed OOM kills** |
| Ground truth | Every OOM confirmed by ≥ 2 of 3 independent channels (10 Hz `memory.events`, `docker events`, kernel log); 0 host-level OOMs; 0 sampler gaps |
| Environment | Ubuntu 26.04 LTS VM (Lima, Apple Virtualization), kernel 7.0, arm64, Docker 29.10.1, cgroup v2, systemd driver, 8 GiB swap, no `systemd-oomd` |

## 1. Method

### 1.1 Workloads and runs

Real applications are driven by seeded load generators (`loadgen/`), each
scenario parameterized relative to the memory limit L
(`scripts/gen_collection_configs.py`):

| App | Scenario | Mechanism | Typical outcome |
|---|---|---|---|
| Redis | R1 steady | fixed keyspace, GET/SET | normal |
| Redis | R2 evict | `maxmemory` 1.2 L + LRU | swap on: pressure; off: OOM |
| Redis | R3 fork-COW | 0.9 L dataset, overwrites, BGSAVE every 10 s | swap on: pressure; off: OOM |
| Redis | R4 growth | unbounded keyspace growth, L/150 MiB/s | OOM |
| Redis | R5 burst | growing bursts of 1 MiB values | OOM / pressure / normal |
| PostgreSQL | P1 steady | OLTP on a table that fits | normal |
| PostgreSQL | P2 cache thrash | range scans over a 1.5 L table | pressure |
| PostgreSQL | P3 work_mem | ramp of concurrent in-memory sorts | OOM (backends; postmaster recovers) / pressure |
| PostgreSQL | P4 connection ramp | sessions each filling `temp_buffers` | OOM |
| PostgreSQL | P5 index | CREATE INDEX, growing `maintenance_work_mem` | pressure / OOM |

The collection design:

- **Main matrix:** 10 scenarios × limits {256, 512, 1024} MiB × swap
  {off, 1×L} × 2 repeats = 120 runs.
- **Held-out limit:** 768 MiB × swap {off, on} × 10 scenarios = 20 runs,
  never trained on.
- **Observed classes:** 61 OOM, 44 pressure, 33 normal. The run class is
  pre-registered and deliberately PSI-free: pressure means ≥ 30 s of
  `memory.events:max` growth and no OOM.

### 1.2 Ground truth (D29)

Each run records three evidence channels:

- the sampler's 10 Hz `memory.events`/`memory.events.local` changes;
- `docker events` (`oom`);
- the kernel log (`oom-kill:constraint=…,oom_memcg=…`).

An OOM event is *confirmed* when at least two channels agree within 2 s.
It is attributed to the container's own limit when the kernel reports
`CONSTRAINT_MEMCG` with the container's memcg; a `CONSTRAINT_NONE` (host)
kill would invalidate the run. In E0 all three channels agreed within
~0.05 s, and time-to-OOM varied < 0.5 % between repeats. `memory.events:max`
(reclaim at the limit) is never treated as an OOM.

The application process is not PID 1, so the cgroup outlives the victim and
the final counters are read reliably. This fixed a race the v1 collector
lost.

### 1.3 Labels, features, splits

- **Labels:** y_H(t) = 1 if a confirmed OOM occurs in (t, t+H], for
  H ∈ {10, 30, 60} s, with 30 s of history.
  - The 60 s after each event are excluded.
  - Tails of runs that end without an event are censored.
  - Positives need no populated horizon, since a run may legitimately end
    at its OOM.
- **Feature sets** (D30), each signal summarized by last/mean/max/std/
  slope/delta over the window:

  | Set | Contents |
  |---|---|
  | **U** | usage, limit, usage ratio, headroom, swap, anon/file, growth |
  | **C** | U plus reclaim counters (`pgscan`, `pgsteal`, `workingset_refault_*`, `pgmajfault`) and `memory.events` max/high deltas — the strong conventional baseline |
  | **C+P** | C plus PSI some/full avg10/60/300 and stall deltas |
  | **P** | PSI plus limit and usage ratio |

  Label sources (`oom`, `oom_kill`, load-generator output) are forbidden as
  features, and a test enforces it.
- **Splits** (D31): whole configuration cells (all repeats) go to
  train/val/test (60/20/20), stratified by app × scenario, over 5
  partitions. The 768 MiB runs are a separate held-out split.

### 1.4 Models and protocol

- **Rules:** usage ratio ≥ τ; time-to-limit (linear extrapolation of
  usage + swap to limit + swap capacity) < H; PSI some.avg10 ≥ τ.
- **Learned models:**
  - class-weighted logistic regression, random forest and XGBoost on the
    tabular features;
  - a GRU on the raw 30 × d window, with one masked BCE output per
    horizon.
- **Nested validation** (D38): grouped 5-fold out-of-fold scores over
  train+val choose the grid point, the alarm threshold (best recall at the
  false-alarm budget) and an isotonic calibrator. The model is refit on
  train+val and scored **once** on the test split.
- **Seeds and replicates:** XGBoost and GRU use 3 seeds; RF uses 1 (D41).
- **Metrics:**
  - **Primary — event recall** at ≤ 2 FA/h, with lead time ≥ 5 s.
    - The pre-registered *strict* rule requires the alarm episode to start
      in [e−H, e−5 s].
    - The *overlap* rule (D37, deviation) counts any alarm active in that
      window.
  - **Secondary:** PR-AUC, ROC-AUC, Brier, ECE, lead time, a budget sweep
    of 2/5/10/20 FA/h (D39, post-hoc), and ΔPR-AUC.
  - **Inference:** paired **cluster bootstrap over unique runs** (D36);
    runs repeated across partitions and seeds count once.

## 2. Results

### 2.1 E1 — PSI ablation (test split, H = 30 s)

| Model | Set | Recall (strict) | FA/h | Recall (overlap) | Lead (median s) | PR-AUC | ROC-AUC | ECE |
|---|---|---|---|---|---|---|---|---|
| XGBoost | U | 0.189 | 0.38 | 0.189 | 19.2 | 0.458 | 0.926 | 0.038 |
| XGBoost | **C** | **0.197** | 0.54 | 0.197 | 22.6 | 0.438 | 0.928 | 0.035 |
| XGBoost | **C+P** | **0.174** | 0.87 | 0.174 | 20.5 | 0.452 | 0.926 | 0.036 |
| XGBoost | P | 0.000 | 0.65 | 0.045 | 44.9 | 0.168 | 0.742 | 0.043 |
| GRU | C | 0.182 | 0.05 | 0.189 | 15.8 | 0.492 | 0.925 | 0.036 |
| GRU | C+P | 0.106 | 0.33 | 0.144 | 16.1 | 0.517 | 0.927 | 0.041 |
| Logistic reg. | C | 0.091 | 1.14 | 0.091 | 28.5 | 0.328 | 0.856 | 0.052 |
| Logistic reg. | C+P | 0.045 | 0.33 | 0.068 | 21.8 | 0.336 | 0.854 | 0.053 |
| Random forest | C | 0.000 | 0.00 | 0.000 | – | 0.283 | 0.924 | 0.037 |
| Random forest | C+P | 0.000 | 0.98 | 0.000 | – | 0.277 | 0.921 | 0.039 |
| Rule: time-to-limit | – | 0.000 | 0.65 | 0.000 | – | 0.438 | 0.789 | – |
| Rule: PSI ≥ τ | – | 0.000 | 0.82 | 0.136 | 45.8 | 0.196 | 0.513 | – |
| Rule: usage ≥ τ | – | 0.000 | 0.49 | 0.000 | – | 0.096 | 0.636 | – |

How to read the table:

- Recall and false alarms are pooled over 5 partitions (× 3 seeds for
  XGBoost/GRU).
- There are 44 evaluable events per seed over 75 unique test runs; 24 more
  OOMs happened too early in a run to be evaluable.

**Paired C+P − C differences in event recall** (cluster bootstrap, 95 %
CI). Δrecall uses the strict rule; ΔPR-AUC uses all test windows.

| Model | H | Scope | Δrecall | ΔFA/h | ΔPR-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **30** | **all (primary)** | **−0.023 [−0.052, 0.000]** | +0.33 [−0.15, 1.01] | +0.014 [−0.010, 0.040] |
| XGBoost | 30 | Redis | −0.019 [−0.062, 0.000] | +0.93 [0.00, 2.32] | |
| XGBoost | 30 | PostgreSQL | −0.026 [−0.067, 0.000] | −0.21 [−0.51, 0.00] | |
| XGBoost | 10 | all | −0.026 [−0.071, 0.000] | −0.38 [−0.84, 0.05] | −0.008 [−0.024, 0.010] |
| XGBoost | 60 | all | +0.057 [0.021, 0.109] | +0.05 [−0.22, 0.34] | +0.007 [−0.004, 0.022] |
| GRU | 30 | all | −0.076 [−0.177, 0.008] | +0.27 [−0.11, 0.84] | +0.025 [−0.066, 0.089] |
| GRU | 60 | all | 0.000 [−0.046, 0.048] | 0.00 [−0.45, 0.41] | +0.036 [−0.035, 0.080] |
| Logistic reg. | 30 | all | −0.045 [−0.115, 0.000] | −0.82 | +0.007 [−0.029, 0.042] |
| Logistic reg. | 10/60 | all | | | +0.032 [0.009, 0.062] / +0.045 [0.002, 0.089] |
| Random forest | 30 | all | 0.000 [0.000, 0.000] | +0.98 | −0.006 [−0.018, 0.002] |

Verdict under the pre-registered decision rule: **no evidence that PSI adds
predictive information** for the primary endpoint. Two secondary contrasts
favor PSI, and none is consistent across models or horizons:

- XGBoost at H = 60 s;
- the weakest model's (logistic regression) PR-AUC at H = 10/60 s.

The PSI-only set P is far weaker than any conventional set (XGBoost PR-AUC
0.17 vs 0.44). The GRU and XGBoost reach the same quality, so model capacity
is not the bottleneck.

![Detection curves](../artifacts/plots/oom/detection_curves_test.png)

*Event recall vs. false alarms per hour (overlap rule, H = 30 s), mean over
replicates. The C (blue) and C+P (red) curves overlap for every model.*

### 2.2 E2 — Horizon

The budget sweep below uses the overlap rule; each threshold is chosen out
of fold (D39, post-hoc).

| XGBoost, recall @ budget | 2/h | 5/h | 10/h | 20/h |
|---|---|---|---|---|
| C, H = 10 | 0.05 | 0.32 | 0.68 | 1.00 |
| C+P, H = 10 | 0.03 | 0.29 | 0.73 | 1.00 |
| C, H = 30 | 0.20 | 0.44 | 0.75 | 1.00 |
| C+P, H = 30 | 0.17 | 0.49 | 0.78 | 1.00 |
| C, H = 60 | 0.16 | 0.26 | 0.71 | 1.00 |
| C+P, H = 60 | 0.21 | 0.24 | 0.70 | 1.00 |

- **Lead time:** median lead time grows with the horizon (~8 s at H = 10,
  ~21 s at H = 30, ~24–34 s at H = 60).
- **Recall:** recall at a fixed budget does not.
- **What the budget means:** with ~5-minute runs, one false alarm per run is
  12/h, so the 10/h column means "roughly one false alarm per run". At
  20/h every model degenerates to "always alarm" (recall 1).
- **PSI:** in the budget sweep PSI's differences stay within ±0.05 except
  one, and none survives across horizons.

![Budget sweep](../artifacts/plots/oom/budget_sweep_test.png)
![Lead times](../artifacts/plots/oom/lead_time_cdf_test.png)

### 2.3 E3/E4 — Generalization (limit-normalized features)

| Experiment | XGBoost C recall (strict) | C+P | Δrecall [95 % CI] | PR-AUC C → C+P |
|---|---|---|---|---|
| Train Redis → test PostgreSQL | 0.000 | 0.000 | 0.000 [0, 0] | 0.314 → 0.309 |
| Train PostgreSQL → test Redis | 0.000 | 0.000 | 0.000 [0, 0] | 0.320 → 0.338 |
| Leave out 256 MiB | 0.046 | 0.000 | **−0.046 [−0.088, −0.011]** | 0.730 → 0.719 |
| Leave out 512 MiB | 0.140 | 0.180 | +0.040 [0.000, 0.082] | 0.705 → 0.704 |
| Leave out 1024 MiB | 0.050 | 0.083 | +0.033 [−0.011, 0.067] | 0.658 → 0.649 |
| Held-out 768 MiB | 0.214 | 0.271 | +0.057 [0.000, 0.089] | 0.738 → 0.751 (Δ +0.013 [0.000, 0.030]) |

- **Across limits:** limit-normalized features transfer well within an
  application (PR-AUC ~0.65–0.75 on unseen limits, higher than the E1
  absolute-feature models at 0.44).
- **Across applications:** transfer fails at every operating point for both
  feature sets.
- **Cross-app budget sweep (post-hoc):** for PostgreSQL → Redis at 10 FA/h,
  C+P recalls more (0.31 vs 0.17; Δ +0.14 [0.06, 0.22]). It also raises
  more false alarms in practice (6.7 vs 2.7 per hour), so this is a
  different operating point, not a free gain.
- **Across limits, PSI's sign flips** (hurts at 256 MiB, neutral or slightly
  positive at 512/768/1024).

### 2.4 E7 — Where would PSI help? (XGBoost, H = 30 s, test)

| Stratum | Events | Recall C | Recall C+P | Δ [95 % CI] |
|---|---|---|---|---|
| swap off | 96 | 0.00 | 0.00 | 0.00 [0, 0] |
| swap on | 36 | 0.72 | 0.64 | [−0.167, 0.000] |
| PostgreSQL P4 (connection ramp) | 36 | 0.56 | 0.50 | [−0.111, 0.000] |
| Redis R4 (steady growth) | 30 | 0.20 | 0.17 | [−0.111, 0.000] |
| all other OOM mechanisms (R2, R3, R5, P3, P5) | 66 | 0.00 | 0.00 | 0 |

- **H2 (PSI helps more with swap) is not supported.** Swap makes OOMs
  predictable, because swap fill is a visible, conventional precursor; PSI
  adds nothing on top.
- **Fast mechanisms are invisible to every feature set at 2 FA/h:** fork
  copy-on-write, sort bursts, evict-with-overcommit and value bursts.
- **False alarms** at the primary operating point fall in pre-OOM runs,
  away from the event. They are almost never on normal runs, and only C+P
  fires on pressure runs (0.8/h).

### 2.5 E6 — Closed-loop prevention

**Setup.** Live sessions at the never-trained 768 MiB limit, swap off:

- two bounded-demand transients:
  - Redis R5 — a 40 s ramp of 1 MiB values to ~1.05 L after a 60 s
    warm-up;
  - PostgreSQL P3 — a ramp of concurrent sorts capped at ~1.2 L;
- every policy runs on identically seeded containers, 4 repeats;
- the OOM-risk policy raises `memory.max` by 25 % of the base limit per
  alarm, within a 1.5× budget, and decays after 30 s without alarm. Every
  write still passes the unchanged safety gate.

The ML policies are XGBoost on *normalized* C or C+P, H = 30 s (D42). The
`_fa10` policies use the same models with an out-of-fold threshold at
10 FA/h. They were added **post hoc** (D43), after a smoke test showed the
2 FA/h thresholds never fire.

| Scenario | Policy | Sessions with OOM | Extra memory (MiB·s, mean) | Peak limit (MiB) | Client errors | Availability |
|---|---|---|---|---|---|---|
| Redis R5 transient | none | 4 / 4 | 0 | 768 | 5 | 0.98 |
| | fixed +25 % | **0 / 4** | 45,888 | 960 | 0 | 1.00 |
| | usage rule (2 FA/h) | 4 / 4 | 0 | 768 | 6 | 0.98 |
| | ML-C (2 FA/h) | 4 / 4 | 0 | 768 | 5 | 0.98 |
| | ML-C+P (2 FA/h) | 4 / 4 | 0 | 768 | 6 | 0.98 |
| | ML-C @10 FA/h (post hoc) | 1 / 4 | 44,256 | 1,104 | 2 | 0.99 |
| | ML-C+P @10 FA/h (post hoc) | **0 / 4** | 57,650 | 1,152 | 0 | 1.00 |
| PostgreSQL P3 sorts | none | 4 / 4 | 0 | 768 | 10 | 0.97 |
| | fixed +25 % | 4 / 4 | 57,408 | 960 | 10 | 0.97 |
| | usage rule / ML-C / ML-C+P (2 FA/h) | 4 / 4 each | 0 | 768 | 8–12 | 0.97 |
| | ML-C @10 FA/h | 4 / 4 | 27,888 | 960 | 10 | 0.97 |
| | ML-C+P @10 FA/h | 4 / 4 | 46,128 | 1,152 | 11 | 0.97 |

**Findings:**

1. At the pre-registered operating point (2 FA/h) no warning policy ever
   intervened, so each behaved exactly like "no intervention". This holds
   for the usage rule, ML-C and ML-C+P alike. This is the closed-loop face
   of the E1 result: thresholds strict enough for a low false-alarm rate
   are too strict to act on these transients.
2. **Redis transient:**
   - at 10 FA/h the warning policies do prevent OOMs: C+P in 4/4 sessions,
     C in 3/4;
   - with 4 sessions per cell this difference is not distinguishable from
     chance (Fisher exact p = 1.0);
   - C+P used 30 % more extra memory than C (and reached the full 1.5×
     budget);
   - a static +25 % over-provision also prevented all 4 OOMs, with less
     extra memory than ML-C+P and no client errors.
3. **PostgreSQL sort ramp:** no policy prevented the OOM. The sorts' peak
   demand plus PostgreSQL's per-backend overhead exceeded even the 1.5×
   budget, and the final sorter arrives faster than a 25 %-per-alarm boost
   with a 2 s write interval can follow.
4. **H4 (C+P prevents more OOMs per MiB·s than C) is not supported.** In
   these transients a predictive controller offered no advantage over
   static over-provisioning.

![E6 trade-off](../artifacts/plots/oom/e6_tradeoff.png)

### 2.6 Robustness (Day 11)

The primary comparison was re-run while changing one evaluation choice at a
time: XGBoost, C vs C+P, H = 30 s, 5 partitions, seed 0, test split. Results
are in `artifacts/metrics/oom/sens_*_summary.json`.

| Setting | Recall C → C+P (strict) | Δrecall [95 % CI] | ΔPR-AUC [95 % CI] |
|---|---|---|---|
| defaults (merge gap 3 s, min lead 5 s, cooldown 60 s) | 0.250 → 0.182 | −0.068 [−0.156, 0.000] | +0.010 [−0.022, 0.034] |
| merge gap 1 s | 0.000 → 0.045 | +0.045 [0.000, 0.118] | +0.010 [−0.022, 0.034] |
| merge gap 10 s | 0.250 → 0.182 | −0.068 [−0.156, 0.000] | +0.010 [−0.022, 0.034] |
| min lead 2 s | 0.244 → 0.244 | 0.000 [0.000, 0.000] | +0.010 [−0.022, 0.034] |
| min lead 10 s | 0.227 → 0.159 | −0.068 [−0.159, 0.000] | +0.010 [−0.022, 0.034] |
| post-event cooldown 30 s (dataset rebuilt) | 0.143 → 0.159 | +0.016 [0.000, 0.056] | +0.018 [−0.012, 0.054] |
| post-event cooldown 120 s (dataset rebuilt) | 0.243 → 0.135 | **−0.108 [−0.226, −0.025]** | +0.029 [−0.030, 0.087] |

- **The conclusion is unchanged.** No setting shows evidence that PSI
  improves recall, and one shows PSI hurting.
- **The strict rule is fragile.** With a 1 s merge gap, alarm episodes
  fragment and recall collapses for both sets. This is a property of the
  rule, not of PSI.
- **Not done:** the single invalid run (an unconfirmed event) stays excluded
  as pre-registered, and the optional third repeat was not collected.

## 3. Interpretation

1. **PSI measures memory stall, and most container OOMs on this platform
   happen without much stall.**
   - With swap, the kernel swaps cold anonymous pages from Redis/PostgreSQL
     cheaply. PSI stayed below ~1 % in the minutes before many Redis OOMs
     (D35), while swap fill rose linearly to the kill.
   - Without swap, anonymous growth hits the limit and the OOM killer acts
     within seconds. There is no reclaim phase to stall on.
2. **When PSI does rise, it is redundant.**
   - In the scenarios with real pressure — PostgreSQL cache thrash (PSI ~3
     %) and Redis copy-on-write with swap (PSI up to 8.5 %) — pressure was
     *survivable*.
   - PSI is therefore as much a signal of "pressure that will not end in
     OOM" as of danger. The conventional reclaim counters (`pgscan`,
     refaults, `memory.events:max`) already carry the same timing.
3. **The difficulty is the operating point, not the model.**
   - Even the best OOM warning (XGBoost/GRU on conventional features) is
     useful only at about one false alarm per run.
   - Rules from the operator's toolbox fail at a strict budget:
     - usage ≥ τ is fooled by caches and evicting servers, which sit at
       99.8 % of the limit for minutes without an OOM;
     - time-to-limit extrapolation is fooled by bursts.
4. **The v1 closed-loop claim stays retracted.** The with-PSI controller's
   input was zero throughout (D27). The present study, designed to give
   PSI a fair chance, finds no benefit either.

## 4. Limitations

- **Platform:**
  - one host (an arm64 Lima VM on Apple silicon) and one kernel (7.0);
  - swap on a fast virtual disk, which makes swap stalls unusually cheap.
    PSI may behave differently on slow disks, under zswap, or with memory
    pressure from neighboring cgroups. Neighbor-induced pressure is the
    stressor experiment from the plan, which was not run.
- **Workloads:** two applications with scripted, seeded load. The load
  patterns are synthetic even though the memory mechanisms are real.
- **Scale:**
  - 140 runs and 140 OOM events, with 2 repeats per configuration cell;
  - CIs are run-level and wide-ish (75 unique test runs);
  - effects smaller than ~±0.05 in recall cannot be excluded.
- **Analysis choices:**
  - the overlap rule (D37), nested validation (D38) and the budget sweep /
    ΔPR-AUC (D39) were adopted after seeing validation data;
  - the strict pre-registered endpoint is reported throughout, and the
    conclusions do not depend on the deviations.
- **Run length:** ~5-minute runs make false alarms per hour coarse and
  front-load OOMs. 24 events per seed were non-evaluable (too early).

## 5. Reproduction

See the README "v2" section:

1. Create the Lima VM.
2. `scripts/run_v2_pipeline.sh all` runs, in order: validate → build
   images → E0 → collect → dataset → E1–E7 → E6 → figures.

Raw data (230 MB) is published as `oom_v2_raw.tar.gz` with a SHA-256
manifest (`artifacts/release/`); configs and seeds fully determine every
run.

## 6. Generative AI declaration

Generative-AI tooling (Claude, via Cursor) was used to implement code,
run experiments, and draft documentation under the direction of the
project team. The research question, pre-registration, and acceptance of
every deviation were reviewed by the team. All results are reproducible from
the committed code, configs, and published raw data.
