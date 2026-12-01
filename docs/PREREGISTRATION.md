# Pre-registration — v2 OOM prediction study

Fixed on 2026-12-01, **before any v2 data was collected** (git history is the
timestamp). Changes after data collection are allowed only as clearly
labeled deviations in the final report.

## Research question

Does Linux PSI, added to strong conventional cgroup memory metrics, improve
early prediction of actual container OOM kills in real applications, and
can such predictions prevent OOM kills without excessive extra memory?

## Hypotheses

- **H1 (primary).** For horizon H = 30 s, an XGBoost classifier on feature
  set C+P detects more OOM events than the identical classifier on C, at the
  same false-alarm budget.
- **H2.** The PSI benefit (if any) is larger with swap enabled than with
  swap disabled.
- **H3.** The PSI benefit transfers across memory limits and across
  applications (Redis <-> PostgreSQL).
- **H4.** A closed-loop policy driven by C+P predictions prevents more OOM
  kills per extra MiB-second than the same policy driven by C predictions.

A null result for H1 is a valid outcome and will be reported as such.

## Data

- **Applications:** Redis 7.4 (scenarios R1-R5), PostgreSQL 16 (P1-P5).
  Synthetic v1 workloads are not part of the primary analysis.
- **Factors:** limit in {256, 512, 1024} MiB; swap off (`--memory-swap` =
  limit) or on (swap = 1x limit); 2 repeats. A 768 MiB limit is collected for
  cross-limit evaluation only and never trained on.
- **Sampling:** 1 Hz metrics; `memory.events(.local)` at 10 Hz.
- **Run class** (collection stratum, not a label): `oom` if >= 1 confirmed
  memcg_target OOM; `pressure` if no OOM and `memory.events:max` grew during
  >= 30 s of the run; otherwise `normal`. The pressure criterion deliberately
  does not use PSI.

## Labels

- `y_oom_H(t) = 1` iff a **confirmed memcg_target OOM** (D29) occurs in
  (t, t + H], for H in {10, 30, 60} s.
- Windows inside [event, event + 60 s] are excluded (post-event).
- For runs that did not end in an event, windows with t + H beyond the last
  sample are censored (excluded for that H).
- Windows whose 30 s history contains a sampling gap > 2.5 s are excluded;
  excluded counts are reported per label.
- Runs with a global OOM, an unrelated crash, or an unconfirmed (single
  channel) event are excluded from the primary analysis and counted.

## Features

- **History:** 30 s.
- **Aggregates:** last, mean, max, std, slope, delta per signal.
- **U:** current, limit, usage ratio, headroom fraction, current delta,
  swap, swap delta, anon, file.
- **C:** U + per-step deltas of `memory.events` `max` and `high` +
  `memory.stat` `pgscan`, `pgsteal`, `workingset_refault_anon`,
  `workingset_refault_file`, `pgmajfault` deltas.
- **P:** PSI some/full avg10/avg60/avg300, some/full stall-ms deltas.
- **Sets:** U, C, C+P, P (P also includes limit and usage ratio).
- **Forbidden:** `memory.events` `oom`, `oom_kill`, `oom_group_kill`; any
  load-generator output; run/config identifiers; time since run start.

## Models

- **Rules:** usage ratio >= tau; time-to-limit < H; PSI some.avg10 >= tau.
- **Learned:** logistic regression, random forest, **XGBoost (primary)**,
  GRU (sequence).
- **Training:** one model per horizon; class weights for positives; one
  small hyperparameter grid shared by every feature set and tuned on
  validation; probability calibration on validation.

## Splits

- Whole configuration cells (all repeats) are assigned to train/val/test
  (60/20/20), stratified by app x scenario.
- K = 5 partitions x 3 model seeds.
- The test split is evaluated once, after all modeling choices are frozen.

## Primary endpoint

- **Metric:** event-level detection rate at the alarm threshold that gives
  <= 2 false alarms per monitored hour on the validation split.
- **Detection:** an OOM event e is detected if an alarm episode starts in
  [e - 30 s, e - 5 s]. Episodes merge alarms separated by <= 3 s.
- **False alarm:** an episode not followed by an event within 30 s of its
  start.
- **Comparison:** Delta = recall(C+P) - recall(C), XGBoost, H = 30 s, per
  application.
- **Inference:** paired bootstrap over test runs (2000 resamples), pooled
  over partitions and seeds; 95% CI.

**Decision rule:**

- CI lower bound > 0: "PSI adds predictive information".
- CI contains 0: "no evidence of benefit".
- CI upper bound < 0: "PSI hurts".

## Secondary endpoints (reported, not used for the headline)

- PR-AUC.
- ROC-AUC.
- Precision, recall and F1 at the chosen threshold.
- False alarms per hour on normal runs and on pressure runs.
- Lead-time distribution.
- Brier score and ECE.
- Horizons 10 and 60 s.
- Models other than XGBoost.
- Feature sets U and P.
- Swap-stratified and mechanism-stratified results.
- Cross-limit (768 MiB and leave-one-limit-out).
- Cross-application transfer.

## Closed loop (H4)

- **Scenarios:** Redis R3 (fork-COW) and PostgreSQL P3 (work_mem burst) at
  768 MiB.
- **Policies:** none; fixed +25%; usage-ratio rule; OOM-risk (C); OOM-risk
  (C+P).
- **Repeats:** 4 per cell.
- **OOM-risk policy:** on p >= tau_high, raise `memory.max` by 25%, within a
  1.5x budget, through the unchanged safety gate; decay after 30 s with
  p < tau_low.
- **Outcomes:** OOM kills, false interventions, extra MiB-s above the
  initial limit, peak limit, p99 latency, and client errors.
