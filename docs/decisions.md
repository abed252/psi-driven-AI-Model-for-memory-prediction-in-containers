# Technical Decisions

This file records important architectural and implementation decisions.

## D1 — Metric collection path on Docker Desktop (Phase 0, 2026-07-15)

**Problem.** Containers run inside Docker Desktop's WSL2 utility VM; their
cgroup directories are not visible from Windows or from the Ubuntu WSL distro.

**Alternatives tested (in the order required by the execution spec):**

1. **Read from inside the target container** — works: with cgroup namespaces
   the container's own cgroup appears at `/sys/fs/cgroup/`, and
   `memory.current/max/high/pressure/events/stat/swap.*` are all readable.
   Cost: each `docker exec` sample spawns a Windows process (~100–300 ms) —
   too heavy for 1 Hz multi-container sampling. Kept as validation fallback.
2. **Privileged sidecar (CHOSEN)** — `docker run --privileged --cgroupns=host
   -v /sys/fs/cgroup:/host/cgroup:ro` exposes the VM's full cgroup tree; a
   target's directory is `/host/cgroup/docker/<full-container-id>/`. The
   sampling loop runs inside the VM (native file reads, no per-sample process
   spawn), timestamps from the VM's monotonic `/proc/uptime`.
3. **`docker inspect`** — used to resolve container name → full ID for the
   sidecar path.
4. **Collector inside the docker-desktop distro** — not needed given (2).
5. **Native Docker CE in WSL** — not needed; explicitly avoided (would be a
   second daemon / permanent system change).

**Consequences.** The Phase 1 collector will be a containerized sidecar; data
leaves it via stdout or `docker cp` (see D4).

## D2 — Actuation paths for the Phase 4 controller (verified in Phase 0)

- `memory.max`: **`docker update --memory`** changes a running container's
  limit without restart (verified 256M→512M live). No direct cgroup write
  needed, and Docker's bookkeeping stays consistent.
- `memory.high`: not exposed by the Docker CLI; written directly through a
  **read-write privileged sidecar** (verified write 128M and restore to
  `max`). Required for the Senpai-style reactive mode.

## D3 — Project runs from Windows Python 3.11, not WSL

Ubuntu WSL has no docker CLI integration (enabling it would change Docker
Desktop settings — a persistent change we avoid). Windows has Python 3.11
(`py -3.11`), and all Docker interaction goes through the CLI, which works
identically from Windows. The venv lives in `.venv/` at the repo root.

## D4 — Data transfer avoids Windows bind mounts

The project path contains non-ASCII (Hebrew) characters and lives under
OneDrive; Windows bind mounts into the VM are slow (gRPC-FUSE) and
path-fragile. Probe/collector output therefore leaves containers via
**stdout** (Phase 0 probes) or **`docker cp` / volumes** (Phase 1 collector —
final choice recorded then). Also, Git Bash mangles `/sys/fs/cgroup` arguments
(`MSYS_NO_PATHCONV=1` needed); Python `subprocess` does not — one more reason
all Docker calls go through the Python wrapper (`environment/docker_cli.py`).

## D5 — Docker via CLI subprocess, not docker-py

The `docker` CLI is wrapped in `environment/docker_cli.py` instead of using
the docker-py SDK: no extra dependency pin, no SDK/daemon API version
coupling, and every action in logs/README is reproducible by hand.

## D6 — Missing/unlimited cgroup values are never zero

`memory.max` etc. containing the literal `max` parse to `None` and are listed
as `unlimited_fields`; absent files are listed in `missing_fields`. Malformed
content raises. This enforces the spec rule that missing data must be explicit,
not silently zeroed (tests: `test_units.py`, `test_cgroup_reader.py`).

## D7 — Kernel PSI averages are preserved as-is, plus cumulative total

`memory.pressure` parsing keeps the kernel's `avg10/avg60/avg300` (they are
windowed averages, not instantaneous values) **and** the cumulative `total`
microseconds, from which per-interval stall deltas will be derived in feature
engineering (spec requirement).

## D8 — Environment reports carry a stable `validation_id`

Each `psi-validate-env` run saves JSON with a content-hash ID; Phase 1 run
metadata references it (`env_validation_id`) so every dataset row is
traceable to the validated environment it was collected under.

## D9 — Raw run data is JSON Lines streamed over stdout (Phase 1, 2026-07-16)

The sampler sidecar emits one JSON object per sample on stdout; the host
streams it into `data/raw/<run_id>/samples.jsonl` with per-line flushes.
Rationale: (a) implements D4 — no Windows bind mounts; (b) preserves *all*
raw fields (`memory.stat` has ~50 keys that vary by kernel; a fixed CSV
schema would drop or zero them, violating the no-silent-zero rule); (c) a
crash loses at most one line. The Phase 2 dataset builder converts JSONL to
feature tables; raw files stay immutable.

## D10 — One image serves workloads, sampler, and sidecar writes

`psi-workloads:latest` (python:3.11-alpine + stdlib-only scripts) is used for
workload containers, the sampler sidecar, and the dashboard's stream. One
image digest in run metadata pins everything that ran; no version skew
between workload and collector.

## D11 — Workload scripts are standalone stdlib files, not package modules

`workloads/*.py` import only the stdlib and their sibling `wl_common.py`, so
the container needs no pip install and the image builds in seconds. Host-side
unit tests load them via importlib with the directory on sys.path — the same
layout they see inside the image at /app.

## D12 — Pressure needs allocation + re-touching, and swap-backed limits

Simply allocating past `memory.max` gets a container OOM-killed with PSI
still ~0. The leak/bursty workloads therefore (a) run with
`--memory-swap` > `--memory` so the kernel swaps instead of killing
immediately, and (b) re-touch previously allocated chunks every tick, forcing
refaults of swapped-out pages — the stalls PSI actually measures. Python's
`bytearray(n)` gets uncommitted zero-pages, so every page is written on
allocation and on touch (see `wl_common.py`).

## D13 — OOM detection uses docker's flag OR memory.events

`docker inspect .State.OOMKilled` misses OOM kills of child processes and
`memory.events` counters miss nothing but require the collector to have
sampled in time. Run metadata records both (`oom_killed_flag`,
`final_memory_events`) and derives `oom_observed` as their OR.

## D14 — Calibration thresholds

"Near zero" PSI = some.avg10 < 1% and < 0.2 s cumulative stall; "low" < 5%;
"genuine pressure" ≥ 5% avg10 or ≥ 1 s cumulative stall. These are recorded
in `environment/calibration.py` and in the calibration report so later phases
can revisit them; they are calibration gates, not scientific claims.

## D15 — Feature-group boundary for the ablation (Phase 2, 2026-07-16)

`no_psi` features contain only what a conventional usage-based sizing system
sees: memory.current, memory.max, usage ratio, per-step deltas, swap, and the
anon/file split from memory.stat. `psi` features contain only
memory.pressure-derived values (avg10/60/300 for some/full, per-step stall
deltas). Reclaim counters (pgscan, workingset_refault) are in neither group —
they are pressure-adjacent and would blur the ablation's attribution; they
stay in the raw data for possible future analysis.

## D16 — Window/label discipline

Target = max(memory.current) strictly after the window-end sample, within the
horizon. Windows are discarded when (a) the run ends before the horizon does,
(b) a sampling gap > max_gap_factor x interval touches the window or horizon,
(c) the horizon holds fewer than min_horizon_samples samples, or (d) features
contain NaN (e.g. unlimited memory.max) — discarding is explicit and counted
per run in dataset.json rather than silently filled.

## D17 — Test split locked behind an explicit flag

`psi-train`/`psi-ablate` evaluate on the validation split; the test split is
only computed with `--include-test`. The Phase 2 mini dataset is disposable
pipeline-validation data, so its test split IS evaluated (with the flag) —
the final Phase 5 dataset will keep its test split untouched until the final
evaluation.

## D18 — Scaler applied uniformly, fitted on train only

A StandardScaler is fitted on the training split and applied to all splits
for every learned model — trees don't need it, but a single code path keeps
the with/without-PSI variants and the future LSTM comparable, and the
train-only fit is enforced by test.

## D19 — Leak workloads must die slowly (mini-ablation finding)

With H=30 samples history + 30 s horizon, a window needs the run to survive
61+ s past its start; a leak that OOMs at ~65 s therefore yields almost no
windows, and the ones discarded are exactly the pressure-rich pre-OOM
moments (the spec's complete-horizon rule requires discarding them). Fast
leaks (6-8 MiB/s under 192m+swap) are good for calibration but nearly
useless for datasets. Data-collection configs use slow leaks (~3 MiB/s,
OOM ≥ 115 s) so the pressure phase overlaps valid windows. General rule:
run duration until OOM should be ≥ 2x (history + horizon).

## D20 — LSTM design (Phase 3, 2026-07-16)

The LSTM consumes the dataset's stored window tensors — no separate feature
path — so trees and network see literally the same windows, splits, and
target. Inputs and target are standardized with train-only statistics
(zero-variance guard 1e-6); model selection is early stopping on validation
loss with best-weights restore (the spec's "test only after final model
selection" is therefore structural). Checkpoints are torch .pt files carrying
state dict + normalizer + signal list + config + loss history. Default
architecture is deliberately small (hidden 64, 1 layer): the mini dataset
saturates in seconds on CPU, and honest comparison, not capacity, is the
point at this phase.

## D21 — Controller architecture: policy / safety / actuator separation (Phase 4, 2026-07-16)

Policies only propose values; a stateful SafetyGate applies every mandatory
rule and records why anything was altered or vetoed; actuators perform the
write (dry-run recorder, fake cgroup directory for tests, docker for live).
The loop is source- and actuator-agnostic, so the spec's "test with a fake
cgroup filesystem before live containers" is the same code path as
production. Live memory.max goes through `docker update` (swap scaled
alongside, restored with the recorded original); memory.high through the
privileged sidecar (D2).

## D22 — Senpai-style mode is exempt from the usage floor

The "never below live usage + floor" rule guards memory.max, where a low
value means an OOM kill. Senpai-style control deliberately pushes
memory.high BELOW usage — that throttling is how it probes the real working
set — so its gate runs with enforce_usage_floor=False and its own bound
(min_frac_of_usage, default 0.5) plus the global min-limit/step/rate rules.
memory.max is never touched in this mode.

## D23 — Controller reuses the dataset's signal computation verbatim

The online window (controller/window.py) builds its matrix by calling the
SAME loader._row + compute_signals used by the offline dataset builder, and
a parity test asserts equality on identical samples. A learned policy in
production therefore sees features computed exactly as in training —
train/serve skew is structurally impossible rather than carefully avoided.

## D24 — Full-collection design: loose limits unpin the labels (Phase 5, 2026-07-16)

Under a tight limit with swap, memory.current saturates at the limit, so the
future-peak label cannot express demand beyond it — the "raise the limit
before pressure" signal would be structurally absent from training data. The
full collection therefore mixes tight-limit runs (PSI-rich dynamics) with
loose-limit leak/mixed runs (unpinned growth, labels reflect real demand).
The proposal's label definition (peak memory.current) is kept; the
demand-vs-usage subtlety is discussed honestly in the final report.

## D25 — Mixed workload added for the in-run ambiguity test

workloads/mixed.py cycles a file through the page cache while slowly leaking
anonymous memory: usage pins near the limit almost immediately while true
demand grows underneath (verified: 300 MiB leaked under a 192 MiB limit with
usage flat at the limit and PSI rising to ~5%). This puts the proposal's §1
ambiguity inside a single trajectory, where usage-only models provably lack
the information. Registered as a pressure workload for the quality gates.

## D26 — Closed-loop scoring comes from decision logs only

Session outcomes (OOM events, demand-above-limit growth, avg/p95 headroom,
rewrites, time under pressure, stability) are computed from
decisions.jsonl + docker's OOMKilled flag — no second measurement channel —
so every number in the trade-off curves is traceable to a logged decision.
Headroom for Senpai-style sessions is measured against memory.high (its
control target); other modes against memory.max. Margin-sensitive modes run
once per margin to produce curves, not single points (spec requirement).

## D27 — v2 pivot: predict OOM events, not peak usage (2026-12-01)

**Why.** The peak-usage label saturates at the limit (D24) and PSI showed no
offline benefit. A re-audit of the 22 closed-loop decision logs showed the
with-PSI sessions received PSI = 0.00 at every step, so the v1 closed-loop
"PSI is safer" result was a model-fit difference, not PSI information, and
the "collisions" were `memory.events:max` reclaim events. The v1 claim is
downgraded to inconclusive in README/final report.

**Decision.** The v2 question is whether PSI, on top of strong conventional
cgroup metrics, improves early prediction of *actual* container OOM kills in
real applications (Redis, PostgreSQL), and whether such predictions can
prevent OOMs without excessive memory. Protocol fixed in
`docs/PREREGISTRATION.md` before data collection. v1 code stays; the
regression study becomes a negative-result chapter.

## D28 — Main experiments on native Linux in a Lima VM

Docker Desktop's VM fixes swap/RAM, runs a vendor kernel, and the 1 Hz
sampler demonstrably missed an OOM counter increment (calibration report:
`events at t=[]`). v2 runs on an Ubuntu 26.04 LTS VM (Lima, Apple
Virtualization, arm64, kernel 7.0, 10 vCPU, 24 GiB, 8 GiB swap file) with
Docker Engine, cgroup v2 and the **systemd** cgroup driver, so container
cgroups live at `system.slice/docker-<id>.scope` (`probe.cgroup_relpath`).
No userspace PSI killer (systemd-oomd, earlyoom) may run — it would kill on
PSI itself; `psi-validate-env` now fails if one does. Host facts are
recorded by `scripts/record_host_env.sh`.

## D29 — OOM event evidence and attribution

An OOM label needs kernel evidence, not high usage. Three independent
channels: (1) the sampler polls `memory.events` and `memory.events.local`
at 10 Hz and emits an `event` record on any counter change; (2) `docker
events` (`oom`, `die`); (3) the kernel log (`oom-kill:constraint=...,
oom_memcg=...` lines). An event is **confirmed** when >= 2 channels agree
within 2 s, and classified as memcg_target (target's `oom` and `oom_kill`
grew; kernel `constraint=CONSTRAINT_MEMCG` with the target's memcg),
memcg_parent, global (`CONSTRAINT_NONE` — invalidates the run), app_oom
(application-reported allocation failure, no cgroup counter change), or
crash. `memory.events:max` is never treated as OOM. The application runs
under a small PID-1 supervisor so the cgroup survives the victim's death and
the final counters remain readable.

## D30 — Feature groups U / C / C+P / P (revises D15)

D15 kept reclaim counters out of the no-PSI group, which makes the
comparator weaker than a real operator's toolbox. v2 uses: U (usage-only),
C (U + `memory.events` max/high deltas + memory.stat reclaim counters
pgscan/pgsteal/workingset_refault/pgmajfault), C+P (C + PSI), P (PSI + limit
+ ratio). The primary comparison is C vs C+P. `memory.events` `oom`,
`oom_kill`, `oom_group_kill`, and load-generator outputs are forbidden as
features (they are, or leak, the label); a unit test enforces this.

## D31 — Grouped splits by configuration cell; held-out limit

Repeats of one configuration (app, scenario, limit, swap, app config) are
near-duplicates. v2 splits assign whole configuration cells — all repeats
together — to train/val/test, stratified by app x scenario, over K = 5
partitions. Runs at the 768 MiB limit are never trained on (cross-limit
evaluation only). The run-level leakage check (`validate_assignment`) is
reused unchanged.

## D32 — E0 result and the re-tuned Redis pressure scenarios (2026-12-01)

E0 (12 Redis runs at 512 MiB, `artifacts/reports/e0_feasibility.json`)
passed 5/6 gate items: 6/6 intended OOMs occurred, time-to-OOM varied
< 0.5 % between repeats (160 s swap off, 318 s swap on), every OOM was
confirmed by all three channels with timestamps within ~0.05 s, no sampler
gaps, no global OOM. The pressure item failed: R2 with `maxmemory` = 0.78 L
plateaued at 0.8 L and never touched the limit. Re-tuned (E0b,
`artifacts/reports/e0b_feasibility.json`): `maxmemory` = 1.2 L with swap
gives 3/3 pressure runs (> 200 s of `memory.events:max` growth, no OOM).
Without swap the same configuration OOMs, so R2's intended class depends on
swap. A swap-off R2 at 0.97 L pinned usage at 511/512 MiB for minutes with
no reclaim and no OOM — a natural hard negative for usage-threshold rules.

## D33 — Redis 7 drops RDB page cache; the R3 pressure source is fork COW

Redis 7 releases the page cache of the RDB file after a save, so BGSAVE adds
almost no file pages (8 MiB observed). The R3 pressure mechanism is
copy-on-write between the server and the fork child under heavy overwrites:
~0.13 L per save at L/10 MiB/s of writes. Prefill is 0.9 L so COW crosses the
limit (E0b at 0.8 L peaked at 0.93 L).

## D34 — PostgreSQL setup bug found in calibration, setup made strict

Calibration round 1 showed P1/P2/P5 with ~67 MiB of memory: the table
INSERT used `%` (modulo) in a psycopg query with parameters, which psycopg
parses as a placeholder; then `g * 7919` overflowed int4. The load
generator swallowed both as countable query errors, so the runs looked
"normal". Fixes: `%%` and a bigint cast; setup statements now run in strict
mode (any error aborts the generator), the table's row count is verified,
and the dataset builder excludes any run whose load generator exited
non-zero. Round-1 PostgreSQL P1/P2/P5 runs are discarded; calibration was
repeated (round 2).

## D35 — Early observation: PSI stays near zero in swap-backed Redis growth

In every Redis growth run so far, `memory.current` reaches the limit, swap
fills linearly, and the OOM kill comes when swap is full; PSI `some.avg10`
peaks at 0.0-0.54 % with < 0.4 s of total stall. Swap is fast on this host's
virtual disk and the working set is mostly cold. This is recorded before
any model is trained because it predicts that conventional features
(swap fill, headroom) will carry most of the signal for this mechanism.

## D36 — Cluster bootstrap over unique runs

With grouped partitions, the same run appears in the test split of several
partitions (and in every seed). Pooling replicate counts as independent rows
would count each event several times and shrink the confidence intervals.
The paired bootstrap therefore resamples *unique runs*; a resampled run
brings all of its (partition, seed) counts for both feature sets. This is
the pre-registered "paired bootstrap over test runs", made explicit.

## D37 — Deviation: "overlap" detection rule reported beside the strict rule

The pre-registered rule counts an event as detected only if an alarm
episode STARTS within [e - H, e - 5 s], and calls an episode false if no
event follows within H of its START. On Redis validation runs, memory sits
pinned at the limit for minutes before many OOMs, so a model that warns
early raises one continuous alarm that starts before e - H: the strict rule
scores it as a false alarm AND a miss. Both rules are reported; the strict
rule stays the primary endpoint. The overlap rule (standard in
failure-prediction work): e is detected if any alarm is active in
[e - H, e - 5 s] (lead = e - start of that episode), and an episode is false
only if no event occurs within H after its END. Each rule gets its own
threshold. Alarms are thresholded on raw model scores (calibration is
monotone; isotonic ties coarsened the threshold grid); calibrated
probabilities feed Brier, ECE and reliability diagrams.

## D38 — Deviation: nested (out-of-fold) validation instead of one val split

One partition's validation split holds ~10 runs (~0.4 monitored hours),
so a 2 FA/h budget allowed less than one false alarm and both the grid
choice and the threshold were decided by single runs. Validation is now
grouped 5-fold out-of-fold prediction over train+val (folds by
configuration cell, stratified by scenario): OOF scores select the grid
point, the alarm thresholds and the isotonic calibrator; the model is then
refit on all of train+val and scored once on the test split. The GRU uses
fixed-epoch training (12 epochs) so OOF scores are not early-stopped on
themselves. In development runs (no test access) the OOF pool is train only
and evaluation is on val.

## D39 — Post-hoc secondary analyses: budget sweep and Delta PR-AUC

Even with D37/D38, no learned model reached useful recall at 2 FA/h on
Redis validation data: pressure runs (usage pinned, swap partly filled)
resemble pre-OOM states, and one false alarm per 5-minute run is already
12/h. To characterize the C vs C+P difference beyond a single operating
point, two analyses were added AFTER seeing validation results, and are
labeled post-hoc wherever reported: (1) event recall at FA budgets of
2, 5, 10, 20 per hour (overlap rule, each threshold chosen out-of-fold),
with paired cluster-bootstrap Delta-recall at each budget; (2) window-level
Delta PR-AUC (C+P - C) with a cluster bootstrap over runs. The primary
endpoint and its decision rule are unchanged.

## D37 — Deviation: "overlap" detection rule reported beside the strict rule

The pre-registered rule counts an event as detected only if an alarm
episode STARTS within [e - H, e - 5 s], and calls an episode false if no
event follows within H of its START. On Redis validation runs, memory sits
pinned at the limit for minutes before many OOMs, so a model that warns
early raises one continuous alarm that starts before e - H: the strict rule
scores it as a false alarm AND a miss. Both rules are reported; the strict
rule stays the primary endpoint. The overlap rule (standard in
failure-prediction work): e is detected if any alarm is active in
[e - H, e - 5 s] (lead = e - start of that episode), and an episode is false
only if no event occurs within H after its END. Each rule gets its own
threshold. Alarms are thresholded on raw model scores (calibration is
monotone; isotonic ties coarsened the threshold grid); calibrated
probabilities feed Brier, ECE and reliability diagrams.

## D38 — Deviation: nested (out-of-fold) validation instead of one val split

One partition's validation split holds ~10 runs (~0.4 monitored hours),
so a 2 FA/h budget allowed less than one false alarm and both the grid
choice and the threshold were decided by single runs. Validation is now
grouped 5-fold out-of-fold prediction over train+val (folds by
configuration cell, stratified by scenario): OOF scores select the grid
point, the alarm thresholds and the isotonic calibrator; the model is then
refit on all of train+val and scored once on the test split. The GRU uses
fixed-epoch training (12 epochs) so OOF scores are not early-stopped on
themselves. In development runs (no test access) the OOF pool is train only
and evaluation is on val.

## D39 — Post-hoc secondary analyses: budget sweep and Delta PR-AUC

Even with D37/D38, no learned model reached useful recall at 2 FA/h on
Redis validation data: pressure runs (usage pinned, swap partly filled)
resemble pre-OOM states, and one false alarm per 5-minute run is already
12/h. To characterize the C vs C+P difference beyond a single operating
point, two analyses were added AFTER seeing validation results, and are
labeled post-hoc wherever reported: (1) event recall at FA budgets of
2, 5, 10, 20 per hour (overlap rule, each threshold chosen out-of-fold),
with paired cluster-bootstrap Delta-recall at each budget; (2) window-level
Delta PR-AUC (C+P - C) with a cluster bootstrap over runs. The primary
endpoint and its decision rule are unchanged.

## D40 — Disk-full incident: 19 PostgreSQL runs discarded and re-collected

The postgres image declares a data VOLUME; containers were removed with
`docker rm -f` (no `-v`), so every run left an anonymous volume behind until
the VM's 80 GB disk filled at ~23:37 on 2026-12-01. Ten runs failed to start
("No space left on device" in initdb) and nine completed runs had WAL write
failures in their logs. All 19 were moved to `data/raw/_discarded/disk_full/`
and removed from the resume progress files; the batches were resumed to
re-collect them. Fixes: containers are now removed with `-v`, and the
runner skips any run when less than 5 GiB is free. No Redis run was
affected (no "No space left" in any Redis log).

## D41 — Seeds: three for XGBoost and GRU, one for random forest

The pre-registration lists 3 model seeds for every learned model. The full
E1/E2 grid with nested validation (D38) would take ~7 h on this VM, so the
random forest runs with one seed. XGBoost (the primary model) and the GRU
keep three seeds; logistic regression and the rules are deterministic.
Replication across the 5 grouped partitions — the larger variance source —
is unchanged. Experiments run as one process per partition
(`psi-oom-experiment --partitions k`, 2 threads each) and are merged
(`--merge`) before summarizing.

## D42 — E6 policies use limit-normalized features

Decided after E1-E4 and before any E6 session: the closed loop runs at the
never-trained 768 MiB limit, and E4 showed that limit-normalized feature
sets transfer to unseen limits (held-out 768 MiB PR-AUC ~0.74) far better
than the absolute-MiB sets used in E1 (~0.44). The ML-C and ML-CP policies
are therefore XGBoost on normalized C / C+P, H = 30 s, fitted on partition 0
train+val with an out-of-fold threshold at 2 FA/h (overlap rule, D37/D38).

## D43 — Post-hoc E6 policies at a 10 FA/h operating point; Redis warm-up

E6 smoke sessions (not analysed) showed two issues. (1) The R5 transient
burst began right after prefill, before the controller had 30 samples of
history; a 60 s read-only warm-up (`start_delay_s`) now precedes it.
(2) The ML policies' 2 FA/h thresholds (raw score ~0.98) never fired: the
C+P score rose from 0.1 to 0.93 over the last ~15 s before the OOM but
stayed below threshold. The pre-registered policies are kept unchanged; two
post-hoc policies (ml_C_fa10, ml_CP_fa10) use the same models with
thresholds chosen out-of-fold at 10 FA/h, and are reported as post-hoc.
