# Technical Feasibility and Transition Report

**From:** "Can PSI improve ML prediction of future container memory usage?"
**To:** "Can PSI, combined with conventional cgroup metrics, improve early
prediction (and prevention) of container OOM events?"

Date: 2026-12-01. Based on a full read of the repository at commit
`afd2ebe` (8 commits, last 2026-07-21).

Every statement is tagged:

- **[V]** verified directly in this repository (code, configs, or stored artifacts);
- **[K]** Linux/cgroup-v2 kernel behavior from kernel documentation, still to be
  confirmed on the target kernel in Phase 0;
- **[A]** assumption, needs checking;
- **[P]** proposed design.

Nothing in this report claims that PSI improves OOM prediction. That is the
question the experiments have to answer.

---

## 0. Executive decision

1. **Adopt the OOM pivot, with five modifications.** Predicting a binary,
   operationally meaningful event avoids the structural failure of the old
   target (a peak-usage label that is pinned at the limit, §1.3). Your plan is
   sound. My changes:
   - **(a) Add a strong conventional baseline.** Include reclaim counters and
     `memory.events:max/high` deltas. PSI must beat that baseline, not raw
     usage alone (§2.2).
   - **(b) Add an analytic time-to-limit baseline.** Linearly extrapolate when
     usage will reach the limit (§2.3).
   - **(c) Split by configuration cell, not just by run** (§2.4).
   - **(d) Make swap an explicit experimental factor.** Without swap, PSI
     precursors may barely exist (§2.5).
   - **(e) Run the closed-loop test only on bounded-demand transients.** For an
     unbounded leak, an intervention can only delay the OOM, not prevent it
     (§2.6).
2. **Move the main experiments to native Linux.** Use Ubuntu 24.04 with
   Docker Engine, explicit swap, and `systemd-oomd` disabled. The old Docker
   Desktop/WSL2 path *can* see OOM counters, but it demonstrably misses them
   sometimes and gives no control over swap, kernel, or host memory (§3.3).
   Note: this Mac currently has no Docker and only Python 3.9.6, while the repo
   requires Python 3.11 or newer [V].
3. **Start with Redis, then PostgreSQL.** Keep RocksDB (`db_bench`) as an
   optional third application. Defer CloudSuite and DeathStarBench; their cost
   is out of proportion to what they would add at this stage (§3.8).
4. **Correct the current headline claim before building on it.** The stored
   closed-loop logs do not support "PSI decisively improves closed-loop
   control" (§1.2). This finding is itself a strong argument for the pivot.
5. **Define success to include a rigorous negative result.** If PSI adds
   nothing over strong conventional metrics, the project should say so, and
   where (for example, swap-off or sudden-allocation OOMs). Decide this before
   collecting data.

---

## 1. Verified repository facts

### 1.1 What exists [V]

| Area | Modules | State |
|---|---|---|
| Collection | `workloads/sampler.py` (privileged sidecar, 1 Hz JSONL), `collector/{parsers,cgroup_reader,stream}.py` | Reads `memory.current/max/high/swap.current/swap.max/pressure/events/stat`; missing values are explicit, never zeroed (D6) |
| Orchestration | `workloads/{config,runner}.py`, `configs/*.yaml` | One container per run, from a single stdlib image; `WORKLOAD_SCRIPTS` is hard-coded to 6 synthetic scripts |
| Workloads | `workloads/{steady,leak,file_burst,bursty,trace_replay,mixed}.py` | Synthetic only |
| Environment | `environment/{validate,probe,calibration,docker_cli,report}.py` | Validated on Windows 10, Docker Desktop 29.5.2, WSL2 kernel 6.6.87, VM with 7.4 GiB RAM and 2 GiB swap |
| Dataset | `dataset/{loader,signals,windows,features,splits,quality,builder}.py` | 30-sample history, 30 s horizon, label = future max `memory.current`; run-level splits stratified by workload; train-only scaler; quality gates |
| Models | `models/{baselines,training,lstm,ablation,metrics}.py` | Persistence, p95 heuristic, RF, XGB, LSTM; **regression only** (MSE loss, MAE/RMSE metrics) |
| Controller | `controller/{policies,safety,actuator,loop,window}.py` | fixed / percentile / senpai / learned; safety gate (floor, bounds, step caps, hysteresis, rate limit); dry-run default; restores limits; reuses offline signal code (parity-tested, D23) |
| Evaluation | `evaluation/{experiments,closed_loop,stats,figures}.py` | held-out multi-seed, parameter shift, leave-one-workload-out (LOWO), closed loop; bootstrap CI for MAE only |
| Tests | `tests/unit` (23 files), `tests/integration` (8 files) | 164 `def test_` functions; the walkthrough reports 170 collected, which includes parametrization. Not re-run here because there is no Python 3.11 on this machine |
| Data | `data/raw`, `data/processed` | **Not in git.** Raw runs and models are absent, so old datasets cannot be rebuilt from this clone |

### 1.2 Audit finding: the closed-loop headline is not supported by the logs [V]

I re-read all 22 `decisions.jsonl` files under
`artifacts/controller/closed_loop/`:

| Bursty scenario | PSI some.avg10 max over the session | min memory.max applied | memory.events `max` | `oom_kill` |
|---|---|---|---|---|
| learned no-PSI @5% | 2.94 | 192 MiB | 1501 | 0 |
| learned no-PSI @15% | 0.00 | 128 MiB | 405 | **1** |
| learned no-PSI @30% | 1.43 | 129 MiB | 1280 | 0 |
| learned with-PSI @5% | **0.00** | 199 MiB | 0 | 0 |
| learned with-PSI @15% | **0.00** | 223 MiB | 0 | 0 |
| learned with-PSI @30% | **0.00** | 255 MiB | 0 | 0 |

- In every with-PSI session, the live PSI input was exactly zero for the whole
  session. The with-PSI LSTM behaved more safely because it learned a
  different function during training: it predicted at least 136 MiB during
  idle phases, against at least 63 MiB for the no-PSI model. It did not react
  to live pressure, because there was none. The effect is a difference in
  model fit (one seed, one session per cell), not evidence that PSI
  information helps.
- `time_under_pressure_frac = 0.00` in all 22 sessions.
- The "3,186 limit collisions" are `memory.events:max` increments
  (1501 + 405 + 1280). These count reclaim attempts at the limit, **not**
  OOMs. Only one actual OOM kill occurred across all 22 sessions.
- **Required action:** in `README.md` and `docs/final_report.md` §4/§6,
  downgrade the claim to "inconclusive; an observed difference between two
  model fits, not attributable to PSI input". This is honest, and it motivates
  the pivot.

### 1.3 Other verified issues

- **The old label saturates** [V] (final report §3, D24). Under swap,
  `memory.current` cannot exceed `memory.max`, so tight-limit labels are
  pinned at the limit. This is the main reason the regression target was
  uninformative about PSI.
- **The existing collector misses OOM counters** [V]. The calibration report
  shows the leak OOM was detected by the docker `OOMKilled` flag with
  `events at t=[]`: the 1 Hz sampler never saw the `oom_kill` increment before
  the cgroup was removed. In the closed-loop session it did catch
  `oom: 1, oom_kill: 1`. So capture is **intermittent**, which is unacceptable
  when the event is the label.
- **The windowing rule deletes exactly the windows that matter** [V].
  `windows.py` discards a window when the run ends before `t + horizon`, and
  OOM runs end at the OOM. The new labeler must treat "run ended by an
  observed event" as an observed outcome, not as censoring.
- **The feature-group boundary needs revisiting** [V]. D15 excluded reclaim
  counters (`pgscan`, `workingset_refault`) from both groups. That makes the
  no-PSI baseline weaker than a real operator's toolset. The raw `memory.stat`
  is preserved, so this can be fixed without re-collecting.
- **The runner is single-container** [V]. It runs `docker run <image> python
  /app/<script>`. There is no concept of an application container plus a load
  generator, readiness checks, or app config.
- **Documentation drift** [V]:
  - `README.md` says "Five containerized workloads" (lines 81 and 275), but
    there are six.
  - `final_report.md` says "262+ tests", but there are 164 test functions
    (170 collected per the walkthrough).
  - The README still says "Proposal: placeholder" for the GenAI declaration.
  - The README is Windows/PowerShell-only (`scripts/run_tests.ps1`, backslash
    paths).

---

## 2. Assessment of the proposed pivot

### 2.1 What is good as proposed

- The binary multi-horizon target `y(t,H)`, labels from actual events, no
  post-event negatives, censoring, whole runs per split, and preserved raw
  data are all correct and necessary.
- The three run classes (normal / high-pressure non-OOM / OOM) are the most
  important design element. Without the middle class, any "high usage → OOM"
  classifier looks good.
- Separating `max`, `oom`, and `oom_kill` is correct (§3.5).
- Keeping the stressor experiment separate is correct.
- Rare-event metrics, lead time, and false alarms per hour are correct.

### 2.2 Change: three or four feature sets, not two [P]

Your proposed "no PSI" set already lists memory events and reclaim features.
Make that explicit, and add a weaker and a PSI-only reference:

| Set | Content | Purpose |
|---|---|---|
| **U** usage-only | current, limit, usage ratio, headroom, deltas/slopes, swap, anon, file | What naive sizing systems see |
| **C** strong conventional | U + `memory.events` `max`/`high` deltas + `memory.stat` reclaim counters (`pgscan`, `pgsteal`, `workingset_refault_anon/file`, `pgmajfault`, `file_dirty`/`writeback`) | **Primary comparator.** A careful operator without PSI |
| **C+P** | C + PSI some/full avg10/60/300 + stall deltas | **Primary treatment** |
| **P** PSI-only | PSI + limit/ratio only | Shows standalone information |

**Primary question:** does C+P beat C? The U vs U+P comparison is reported as
secondary, for continuity with the old project.

**Leakage guard:** `memory.events` `oom`, `oom_kill`, and `oom_group_kill`
are never features; they are the label source. Client error counts from the
load generator are never features either.

### 2.3 Change: add analytic baselines [P]

Rules computed from the same window:

1. Usage ratio ≥ τ.
2. **Time-to-limit:**
   `(limit − current) / max(slope_of(anon + swap), ε) < H`, which is a linear
   extrapolation. For slow leaks this may be nearly perfect, and ML must
   be compared against it.
3. PSI some.avg10 ≥ τ, which is what simple PSI-based tools like oomd do.
4. Persistence of the label: "an alarm is active if one was active at t−1",
   for event-level comparisons.

Thresholds are tuned on validation only.

### 2.4 Change: split by configuration cell [P]

Repeats of the same (app, scenario, limit, swap, app config) produce
near-duplicate trajectories. If repeat 1 is in train and repeat 2 is in test,
the test set measures memorization of the configuration.

- **Primary split:** group by configuration cell, stratified by app and
  scenario. All repeats of a cell go to the same split.
- **Variance estimate:** 5 different grouped partitions × 3 model seeds.
- The existing `splits.py` needs a `group_key` parameter. The
  `validate_assignment` leakage check is reused as-is.

### 2.5 Change: swap as a first-class factor [P][K]

Without swap, anonymous growth to `memory.max` triggers reclaim of file pages
only, then a memcg OOM. This can happen in well under a second with little
PSI build-up. With swap (or zswap), the kernel thrashes first, and PSI rises
(this is exactly what D12 had to engineer).

Kubernetes nodes historically run without swap. So:

- report every result separately for swap-off and swap-on;
- the expected and honest outcome may be "PSI helps mainly when swap or
  significant file cache exists".

### 2.6 Change: closed loop only where intervention can work [P]

For an unbounded leak, raising `memory.max` only postpones the OOM, so "OOM
prevented" would measure the session length. Use bounded-demand transients
where a temporary boost actually prevents the kill:

- Redis BGSAVE copy-on-write (COW) spikes under heavy writes;
- a Postgres concurrent large-sort or hash-aggregation burst;
- a Redis burst of large values or pipelines.

Report OOMs prevented, false interventions, extra memory as MiB·s above the
baseline limit, and peak overshoot. Also report application-level outcomes
(throughput, p99 latency) from the load generator.

### 2.7 Things I would not add

- **No new architectures** (transformers, TCNs). An LSTM/GRU is enough, and
  the research question is about features.
- **Survival / time-to-event models** are optional. Estimating time to OOM
  can be a secondary regression on positive windows only, if time permits.
- **No DeathStarBench in this phase**: dozens of containers, x86-centric
  images [A], and multi-cgroup attribution complexity.

---

## 3. Answers to the ten questions

### 3.1 Which modules can be reused without significant change?

| Module | Reuse | Notes |
|---|---|---|
| `collector/parsers.py`, `cgroup_reader.py`, `common/*` | as-is | |
| `collector/stream.py` | as-is, plus an `events` record type | |
| `dataset/loader.py` | small change | Add `stat` reclaim fields and `events.max/high`; keep `_row` shared with the controller (D23) |
| `dataset/signals.py` | extend | New signal groups U/C/P; limit-normalized signals |
| `dataset/features.py` | as-is | The aggregates generalize; just more signals |
| `dataset/splits.py` | small change | Group key = config cell; stratification key |
| `dataset/quality.py` | extend | Event-attribution and censoring gates |
| `dataset/builder.py` | moderate change | `target: oom` mode, `events.csv` output, horizon set |
| `models/lstm.py` | moderate change | `task: classification` → BCE with `pos_weight`, sigmoid output |
| `models/training.py`, `ablation.py` | moderate change | Classifier factory (LR/RF/XGB), N feature sets |
| `evaluation/stats.py` | extend | Generic run-level / paired bootstrap |
| `controller/safety.py`, `actuator.py`, `loop.py`, `window.py` | as-is | Safety gate reused unchanged |
| `controller/policies.py` | extend | Add `oom_risk` policy |
| `environment/*` | extend | Native-Linux checks (§3.3) |
| `workloads/*.py` (synthetic) | keep | Controlled-mechanism experiments and an appendix |

### 3.2 What needs to be added or modified for OOM prediction?

1. **Multi-container run orchestration**: app container + load generator +
   sampler. Add readiness probes, app config templating, and per-run teardown.
2. **Reliable event capture through three independent channels:**
   - sampler fast-path polling of `memory.events` and `memory.events.local`
     at 10 Hz (cheap);
   - `docker events --filter event=oom`;
   - kernel log lines for OOM kills (`journalctl -k` / `dmesg`) with
     `constraint=` and `oom_memcg=`.

   On top of that:
   - keep the cgroup alive after the victim dies by making the app process
     not PID 1 (a small supervisor PID 1); Postgres already survives backend
     kills through postmaster crash recovery [A: verify];
   - poll host `/proc/pressure/memory`, `/proc/meminfo`, and
     `/proc/vmstat:oom_kill` to detect global OOM and host pressure.
3. **Event attribution** (`events/attribution.py`): memcg-target,
   memcg-parent, global, app-level, unrelated crash (§3.5).
4. **Labeler** (`dataset/oom_labels.py`): multi-horizon, post-event exclusion,
   censoring, gap policy (§5).
5. **Classifiers and rare-event metrics**: event-level detection, lead time,
   false alarms per hour, calibration.
6. **Controller** `OomRiskPolicy`: boost or restore `memory.max` with a memory
   budget; an optional app-specific action (Redis `CLIENT PAUSE WRITE`) behind
   the same gate.

### 3.3 Can Docker Desktop/WSL2 reliably capture actual cgroup OOM events?

**Partially, not reliably enough for labels.**

- [V] `memory.events` with `oom`/`oom_kill`/`max` is readable there
  (environment report).
- [V] One OOM was captured in the counters (closed-loop session).
- [V] Another OOM was missed by the counters and caught only by the docker
  flag (calibration). The sampler stops when the cgroup directory disappears,
  so the final increment is a race.
- [V] All containers share a 7.4 GiB VM with 2 GiB of swap fixed by
  Docker Desktop. The runner's own code notes `docker inspect` hanging under
  VM memory pressure. Both are risks for global-OOM contamination and sampler
  stalls exactly before events.
- [A] Kernel log access inside the WSL2 utility VM is unverified.
- The kernel (`6.6.87-microsoft-standard-WSL2`) is Microsoft's build. Swap,
  swappiness, THP and `oomd` are not under experimenter control, which limits
  reproducibility.

The same concerns apply to Docker Desktop on this Mac: a LinuxKit VM with
VM-level caps.

### 3.4 Should we move to native Linux?

**Yes, for all main experiments.**

- **Option 1 (good):** an Ubuntu 24.04 VM you fully control, using Lima or
  UTM on this M4 Pro. That means arm64, about 10 vCPU, 24 GB RAM, and a swap
  file you configure. It is a real Linux kernel with full control of swap,
  sysctls, the systemd cgroup driver, and the kernel log.
- **Option 2 (best for external validity):** an x86_64 bare-metal or cloud
  VM.

Use one architecture for all main experiments and document it. Keep the WSL2
data, if recoverable, only as a secondary environment-transfer check.

Requirements:

- Docker Engine (not Desktop) with cgroup v2 unified and the systemd driver;
- **mask `systemd-oomd`**, which Ubuntu enables and which kills based on
  PSI, a direct confound;
- no earlyoom;
- record `vm.swappiness`, `vm.overcommit_memory`, `min_free_kbytes`, THP
  mode, zswap state, kernel version, and CPU and memory;
- host RAM must be at least 4× the sum of concurrent container limits, so
  global OOM cannot occur;
- the sampler runs in its own cgroup with `memory.min` protection.

### 3.5 Distinguishing container OOM, host OOM, and application failure [K][P]

Semantics [K]:

- `memory.events` in a cgroup is hierarchical (includes descendants);
  `memory.events.local` is not.
- `max` is the number of times usage hit `memory.max` and reclaim ran.
  **This is not an OOM.**
- `oom` is the number of times this cgroup's limit was reached and an
  allocation was about to fail, so the OOM path was taken.
- `oom_kill` is the number of processes in this cgroup killed by any OOM
  killer, which **includes global OOM victims**.

| Class | Required evidence | Label use |
|---|---|---|
| **memcg-target OOM** | target `memory.events.local:oom` +1 **and** `oom_kill` +1; kernel log `constraint=CONSTRAINT_MEMCG`, `oom_memcg=` target path; corroborated by `docker events oom` / exit 137 / `OOMKilled` | **Positive event** |
| **memcg-parent OOM** | parent `oom` +1, target `oom` +0, target `oom_kill` +1; `oom_memcg=` parent path | Separate label; stressor experiments only |
| **Global/host OOM** | kernel log `constraint=CONSTRAINT_NONE`; host `vmstat oom_kill` +1; target `oom` +0 | **Invalidate the run** (should never occur by design) |
| **App-level allocation failure** | no cgroup counter change; Redis `OOM command not allowed` (maxmemory, noeviction), Postgres `ERROR: out of memory` | Not a cgroup OOM. Record as `app_oom`; not a positive |
| **Unrelated crash / external kill** | exit code ≠ 0 with no memcg counters; or 137 with no counters (docker stop timeout, oomd) | Exclude the run; count it in the report |

Rules:

- **Confirmed event:** at least 2 independent channels agree, with timestamps
  within 2 s.
- **Probable event:** one channel only; reported separately and excluded
  from the primary analysis.
- Record the victim (PID and command) from the kernel log. For Redis, a
  killed BGSAVE child is a real memcg OOM in which the server survives.
- Record `memory.oom.group` (whether the whole cgroup is killed) [A: docker
  default is 0].

### 3.6 How to generate the three classes

Classes are **collection-design strata**. Labels come only from evidence.
Each run records `intended_class`, and the derived `observed_class` decides:

- `oom`: at least one confirmed memcg-target OOM;
- `pressure`: no OOM, and pressure was reached;
- `normal`: everything else.

To avoid circularity, define "pressure reached" without PSI: at least 30 s
with `memory.events:max` growing, or usage ≥ 95% of the limit together with a
reclaim-counter (`pgscan`) rate above a threshold. Report the PSI
distribution per class as a *result*.

**Redis** (official image, load generator in Python with redis-py and
deterministic seeds; memtier_benchmark optional):

| Scenario | Mechanism | Intended class |
|---|---|---|
| R1 steady | fixed keyspace ≈ 40% of the limit, GET/SET mix | normal |
| R2 evict | `maxmemory` ≈ 85–90% of the limit, `allkeys-lru`, oversubscribed keyspace | pressure (usage pinned, no OOM) |
| R3 fork-COW | write-heavy load + periodic BGSAVE; limit sized around 1.3–2× RSS | pressure or OOM (killed child or server), varied by limit |
| R4 slow growth | no `maxmemory`, keyspace growth 1–3 MiB/s | OOM |
| R5 burst | large values / pipelined MSET bursts with idle gaps | pressure or OOM |

**PostgreSQL** (official image; pgbench plus custom SQL):

| Scenario | Mechanism | Intended class |
|---|---|---|
| P1 pgbench | TPC-B-like test, dataset fits | normal |
| P2 cache-thrash | dataset ≫ limit, read-heavy; file cache churn | pressure (PSI likely, no OOM) |
| P3 work_mem burst | N concurrent large sorts / hash aggregations, high `work_mem` and `hash_mem_multiplier` | OOM (backend killed, postmaster recovers [A]) |
| P4 connection ramp | ramp connections each holding sizable memory | OOM or pressure |
| P5 index build | high `maintenance_work_mem` CREATE INDEX | pressure or OOM |

**Stressor (appendix only):** a separate `stressor` app sharing a parent
cgroup with Redis under a parent limit. Its own dataset is never pooled with
the main one. It is used only for a train-on-app / test-on-stressor transfer
check.

### 3.7 How many runs are needed?

- **Feasibility (Phase 0, Redis): 12 runs, about 1.5 h.**
  - R1 × 3, R2 × 3, R4 × 3 with swap on, and R4 × 3 with swap off, at one
    limit of 512 MiB.
  - **Gate:**
    - at least 5 of 6 R4 runs OOM, with time to OOM within ±25%;
    - every OOM confirmed by at least 2 channels, timestamps agreeing within
      2 s;
    - R2 runs show `max` growth but no `oom`/`oom_kill`;
    - zero sampler gaps over 2.5 s before events;
    - zero global OOMs.
- **Main collection, per application:** 5 scenarios × 3 limits (256, 512,
  1024 MiB) × 2 swap settings × 3 repeats = 90 runs, plus a held-out limit
  (768 MiB) at 5 × 2 × 2 = 20 runs. That is **110 runs per app, about
  220 total**. At about 5 min each, that is roughly 18–20 h of machine time.
  Run 2–3 concurrent slots only if host headroom is verified and concurrency
  is recorded.
- **Statistical target:** at least 50 confirmed OOM events per application.
  At an event recall of about 0.8, n = 50 gives a 95% CI of roughly ±0.11. To
  detect a Δrecall of about 0.10 between C and C+P, use the paired design:
  the same events are scored by both models, which gives much tighter
  intervals than independent samples. Windows are **not** independent
  (about 30 correlated positives per event), so all CIs come from resampling
  runs or events, never windows.
- Each OOM run must contain at least `history + max_horizon` = 90 s of
  pre-event data (the old D19 rule, generalized).

### 3.8 Which applications to prioritize, and why

| Application | Priority | Why | Cost / risk |
|---|---|---|---|
| **Redis** | 1 | Single process, controllable memory growth, realistic OOM mechanisms (fork COW, unbounded keyspace), a natural pressure class (`maxmemory` + eviction), fast runs | License: RSALv2/SSPL for 7.4+, with an AGPLv3 option in 8.x [A]. Using the binary for research is fine; **Valkey** (BSD) is a drop-in alternative |
| **PostgreSQL** | 2 | Multi-process; shared memory plus file cache plus per-backend memory, a very different mechanism; backend OOM without container death gives multiple events per run | Permissive PostgreSQL License; postmaster recovery semantics need a Phase-1 check |
| RocksDB `db_bench` | 3 (optional) | Single binary; block cache, memtables, compaction; easy to drive into OOM; gives a third app for leave-one-app-out | GPLv2/Apache-2.0 dual license; needs a custom image |
| CloudSuite | defer | Heavy images, limited arm64 support [A], long setup | High |
| DeathStarBench | defer | Multi-container microservices; cross-cgroup attribution is a separate research problem | Very high |

### 3.9 Main scientific risks

1. **Swap-off OOMs may have no PSI precursor.** Mitigation: stratify by swap,
   and report where PSI is uninformative.
2. **The analytic time-to-limit rule may already be near-perfect for slow
   growth.** Mitigation: it is a required baseline, and analysis is
   stratified by mechanism (slow growth, burst, COW, query spike).
3. **Run-type shortcut.** All positives come from OOM runs, so a model can
   separate runs by "style". Mitigation: the pressure class, early negatives
   inside OOM runs, a within-OOM-run metric, and grouped config splits.
4. **Label leakage** through `memory.events:oom` features, load-generator
   errors, or post-event windows. Mitigation: explicit forbidden-feature list
   plus a unit test.
5. **Sampler stalls right before OOM** produce gaps that are excluded, which
   biases positives. Mitigation: protected sampler cgroup, and gap counts
   reported per label.
6. **Absolute-MiB features do not transfer across limits or apps.**
   Mitigation: limit-normalized features (ratio, headroom fraction, slope as a
   fraction of the limit per second) for E3/E4.
7. **Load-generator synthetic-ness.** The application is real, but the
   request pattern is scripted. Mitigation: vary key and value distributions
   (Zipf/uniform) and rates; state this limitation plainly.
8. **Environment dependence** (kernel, arm64 vs x86, a VM). Mitigation:
   record everything; optionally run a small replication on a second machine.
9. **Many metrics × horizons × models invites cherry-picking.** Mitigation:
   pre-register one primary endpoint (§6).
10. **Closed-loop wins that hide false positives behind over-allocation.**
    Mitigation: a memory budget, MiB·s overhead, and a false-intervention rate
    reported next to OOMs prevented.

### 3.10 Minimum set of experiments for a strong submission

1. **E0 feasibility** with the gate passed (§3.7).
2. **E1 PSI ablation**, C vs C+P (plus U, U+P, P), for LR, RF, XGB and GRU,
   plus the rules. Done per app with grouped splits, 5 partitions × 3 seeds,
   and paired CIs.
3. **E2 horizons** 10/30/60 s, with lead-time distributions.
4. **E4 cross-limit** (leave-one-limit-out plus the held-out 768 MiB limit).
   This needs no extra machinery.
5. **E3 cross-app** Redis↔PostgreSQL with normalized features.
6. **E6 reduced closed loop**: 2 bounded-transient scenarios per app × 4
   policies (none, threshold rule, ML-C, ML-C+P) × 5 repeats, plus a
   fixed-overprovision reference.
7. **The corrected old result**, kept as a "negative regression result"
   chapter.

E5 (repeats and CIs) is built into everything above. The stressor and
RocksDB experiments are appendices if time allows.

---

## 4. Proposed architecture [P]

```
                Native Linux host (Ubuntu 24.04, Docker Engine, cgroup v2, systemd driver)
 ┌──────────────────────────────────────────────────────────────────────────────────────┐
 │ psi-run (host Python 3.11)                                                           │
 │   ├─ app container      (redis | postgres | rocksdb | synthetic)  --memory/--memory-swap│
 │   │     PID1 = tiny supervisor (keeps cgroup alive after victim kill)                  │
 │   ├─ loadgen container  (scenario script, seeded)  ── loadgen.jsonl (tput/lat/errors)  │
 │   ├─ sampler sidecar    1 Hz metrics + 10 Hz memory.events(.local) ── samples.jsonl    │
 │   │                     host /proc/pressure, meminfo, vmstat      ── host.jsonl        │
 │   └─ event watchers     docker events (oom/die), journalctl -k   ── events.jsonl       │
 └───────────────┬──────────────────────────────────────────────────────────────────────┘
                 ▼  data/raw/<run_id>/{samples,events,host,loadgen}.jsonl, app.log, meta.json
   events/attribution.py ── confirmed/probable memcg-target OOM, global/app/crash flags
                 ▼
   psi-build-dataset --target oom ── oom_labels.py (multi-horizon, censoring, post-event mask)
                 ▼  tabular.csv, sequences.npz, events.csv, splits.json (grouped), dataset.json
   psi-train / psi-ablate --task classification ── LR | RF | XGB | GRU/LSTM | rules
                 ▼  feature sets U, C, C+P, P   ×   horizons 10/30/60
   psi-experiment oom-{ablation,horizon,cross-app,cross-limit} ── oom_metrics.py
                 ▼  window PR-AUC, event recall @FA/h, lead time, calibration, paired bootstrap CIs
   psi-control --mode oom_risk ── SafetyGate (unchanged) ── DockerActuator | RedisPauseActuator
                 ▼  psi-experiment oom-closed-loop ── OOMs prevented, false interventions, MiB·s
```

---

## 5. Dataset schema [P]

### 5.1 Raw, per run: `data/raw/<run_id>/`

- **`samples.jsonl`**: the existing schema, plus `events_local` (from
  `memory.events.local`), `oom_group`, and `nprocs` (number of processes in
  the cgroup). Keep the full `memory.stat` (already stored).
- **`events.jsonl`** (new), one record per observed event:

  ```json
  {"mono": 123.45, "wall": 1764612345.1,
   "source": "sampler_fast|docker_events|kernel_log|app_log|loadgen",
   "kind": "oom|oom_kill|max_burst|high|oom_group_kill|app_oom|die|restart",
   "cgroup": "/system.slice/docker-<id>.scope",
   "counter_before": 0, "counter_after": 1,
   "victim_pid": 4711, "victim_comm": "redis-rdb-bgsave",
   "constraint": "CONSTRAINT_MEMCG", "oom_memcg": "...", "raw": "..."}
  ```

- **`host.jsonl`** (new, 1 Hz): global PSI memory and io; `MemAvailable`,
  `SwapFree`; `vmstat` `oom_kill`, `pgscan`, `pswpin`, `pswpout`.
- **`loadgen.jsonl`** (new, 1 Hz): ops/s, p50/p99 latency, error counts by
  type. **Never used as features.**
- **`app.log`, `loadgen.log`, `kernel.log`** (filtered to the run window).
- **`meta.json`**, the existing fields plus:

  ```yaml
  app: redis            # redis|postgres|rocksdb|synthetic
  app_version: "7.4.x"
  images: {app: <digest>, loadgen: <digest>, sampler: <digest>}
  scenario: R3_fork_cow
  intended_class: pressure
  config_cell: "redis|R3|limit=512|swap=on|cfg=<hash>"
  repeat_index: 2
  factors:
    limit_mib: 512
    swap_mib: 512       # 0 = swap off
    memory_high_mib: null
    app_config: {maxmemory: null, maxmemory_policy: null, save: "30 1"}
    load: {rate: 20000, concurrency: 16, keyspace: ..., value_size: ..., dist: zipf}
  host: {kernel, arch, cpus, mem_total, swap_total, swappiness, overcommit_memory,
         thp, zswap, oomd_active, docker_version, cgroup_driver, concurrent_slots}
  outcome:
    observed_class: oom
    events: [{t_rel_s, kind, attribution, confidence, victim}]
    exit_code: 137
    oom_killed_flag: true
    invalid_reason: null   # e.g. global_oom, external_kill, sampler_gap
  ```

### 5.2 Processed: `data/processed/<name>/`

- **`events.csv`**: `run_id, event_idx, t_event_s, attribution, confidence,
  victim, n_sources, ts_spread_s`.
- **`tabular.csv`**: keys `run_id, app, scenario, config_cell, limit_mib,
  swap_on, observed_class, window_end_t`; features `<signal>__<agg>` for the
  U, C and P signal groups; labels `y_oom_10, y_oom_30, y_oom_60`
  (`1`/`0`/empty, where empty = censored); `tte_s` (time to the next event,
  empty if none); `excluded_reason`; `split`.
- **`sequences.npz`**: `X (n, H, d)`, `y (n, 3)`, `mask (n, 3)`, `run_id`,
  `end_t`, `signals`, `signal_groups`.
- **`dataset.json`**: target definition, label rules, forbidden features,
  window config, split scheme, counts per split × class × label, and
  provenance (as today).

### 5.3 Labeling algorithm [P]

```
E = sorted confirmed memcg-target OOM event times of the run
ended_by_event = run's last sample is within δ (2 s) of max(E)
for each window end t (stride 1, history H_hist = 30 s):
    if any e in E with e <= t < e + cooldown:     excluded("post_event")   # cooldown >= H_hist
    elif history touches a gap > 2.5·interval:     excluded("gap")
    for each horizon h in {10, 30, 60}:
        if any e in E with t < e <= t + h:         y_h = 1
        elif t + h <= t_last_sample:               y_h = 0
        elif ended_by_event:                       y_h = 0   # an event at t_last > t + h was already handled above
        else:                                      y_h = censored  (excluded for this h only)
```

- Positive windows do **not** require `min_horizon_samples`, since the run
  legitimately ends at the event.
- Probable (single-source) events are kept in a separate label column, not
  the primary one.
- Overlapping positives (about h consecutive windows per event) are kept for
  training but collapsed for event-level evaluation.

---

## 6. Evaluation protocol [P]

**Primary endpoint (fixed before collection):**

- **Metric:** event-level detection rate at the threshold that gives at most
  2 false alarms per monitored hour on the validation split.
- **Setting:** horizon H = 30 s; an alarm counts only if it comes at least
  5 s before the event.
- **Comparison:** feature set C vs C+P with XGBoost.
- **Statistics:** paired run-level bootstrap 95% CI of the difference,
  pooled over 5 grouped partitions × 3 seeds; reported per app.

Everything else is secondary.

Definitions:

- **Alarm episode:** consecutive windows with p ≥ τ. Gaps of 3 s or less are
  merged.
- **Detection:** an event e is detected if an episode starts in
  [e − H, e − 5 s].
- **Lead time:** e minus the start of the earliest episode that is still
  active or within H.
- **False alarm:** an episode with no event within H of its start. The rate
  is reported per hour over all test runs, and separately over the normal
  and pressure runs.
- **Window-level metrics:** PR-AUC (main), ROC-AUC, precision/recall/F1 at τ,
  Brier score, ECE, and reliability diagrams. Probabilities are calibrated
  (Platt or isotonic) on validation.
- **Curves:** detection rate vs false alarms per hour (an AMOC-style curve)
  per model and feature set.

---

## 7. Experiment matrix [P]

| ID | Question | Data | Factors | Models × features | Runs (new) | Output |
|---|---|---|---|---|---|---|
| E0 | Can we create and attribute real OOMs? | Redis, 512 MiB | R1/R2/R4 × swap on/off | none (signal plots, attribution report) | 12 | Gate pass/fail, timestamp agreement |
| E1 | Does PSI add information? | Redis + PG main | 5 scen × 3 limits × 2 swap × 3 rep | {LR, RF, XGB, GRU} × {U, C, C+P, P} + 4 rules | 180 | Primary endpoint, PR-AUC, CIs |
| E2 | How early? | same as E1 | H ∈ {10, 30, 60} | best 2 models × {C, C+P} | 0 | Lead-time CDFs, detection rate vs H |
| E3 | Generalize across apps? | same | train Redis → test PG and the reverse | XGB, GRU × {C, C+P} with normalized features | 0 | Δ vs in-app performance |
| E4 | Generalize across limits? | + held-out 768 MiB | leave-one-limit-out; train small → test large and the reverse | XGB, GRU × {C, C+P} | 40 | Interpolation vs extrapolation |
| E5 | Reproducible? | all | 3 repeats/cell, 5 partitions, 3 seeds | all | (in E1) | CIs everywhere |
| E6 | Can predictions prevent OOM? | Redis R3/R5, PG P3/P4 at a held-out limit | 6 policies × 5 repeats | none, fixed +X%, usage rule, PSI rule, ML-C, ML-C+P | ~120 sessions | OOMs prevented, false interventions, MiB·s, p99 latency |
| E7 | Where does PSI help? | E1 results | swap on/off; mechanism (growth, burst, COW, query) | from E1 | 0 | Stratified Δ |
| E8 (opt) | Does a stressor transfer? | stressor + Redis, parent limit | 2 limits × 3 rep | XGB × {C, C+P} | ~12 | Transfer gap |
| E9 (opt) | Third app | RocksDB | reduced matrix | XGB × {C, C+P} | ~45 | Leave-one-app-out |

**Machine time:** E0 about 1.5 h; E1 + E4 about 18–20 h; E6 about 10 h
(roughly 5 min per session). These can run unattended overnight thanks to the
existing resumability index.

---

## 8. Implementation plan [P]

Effort is for one developer; machine time is separate.

| Phase | Work | Exit gate | Effort |
|---|---|---|---|
| **0a** Docs and claims | Fix README/final-report claims (§1.2/§1.3); add D27+ entries to `decisions.md` | Claims match the logs | 0.5 d |
| **0b** Environment | Ubuntu VM, Docker Engine, swap, oomd masked; port scripts to bash; extend `psi-validate-env` (swap, oomd, kernel log, `memory.events.local`, `oom.group`, arch) | Validator pass on Linux; full test suite green under Python 3.11 | 1.5–2 d |
| **0c** Event capture | Sampler fast-path for events, `host.jsonl`, docker-events and kernel-log watchers, supervisor PID 1, `events/attribution.py` + tests | Synthetic `leak` OOM confirmed by 3 channels, timestamps within 1 s | 2 d |
| **0d** Redis feasibility (E0) | Minimal Redis app + loadgen; 12 runs | §3.7 gate | 2 d |
| **1** Applications | Generalize the runner (app + loadgen), config templates, Redis R1–R5, PG P1–P5, short smoke runs | Each scenario reaches its intended class ≥ 2 of 3 times | 6–8 d |
| **2** OOM dataset | `oom_labels.py`, builder `target: oom`, grouped splits, feature groups U/C/P, normalized signals, forbidden-feature test, quality gates; full collection | Dataset gates pass; ≥ 50 confirmed events per app | 4 d (+ about 20 h collection) |
| **3** Classification | LR/RF/XGB classifiers, GRU/LSTM with BCE, rule baselines, `oom_metrics.py`, `psi-ablate --task classification` | E1/E2 reproducible from a single command | 4 d |
| **4** Generalization | E3/E4/E5/E7 runners, paired bootstrap, figures | Results JSON + figures | 3 d |
| **5** Controller | `OomRiskPolicy` (boost/decay within a budget), optional Redis pause actuator, `oom_closed_loop.py`, E6 | Safety tests green; E6 complete | 4–5 d (+ about 10 h sessions) |
| **6** Deliverables | README, walkthrough, methodology, results, limitations, reproduction guide, diagrams, final report; publish the dataset (raw JSONL, compressed) and configs | Reproduction from a clean checkout | 3–4 d |

**Total: about 31–37 developer-days plus about 32 h of unattended machine
time.** Phases 0 and 1 carry most of the technical risk. Do not start
Phase 2 before the E0 gate passes.

**If time is short, cut in this order:** E9, then E8, then PostgreSQL P5, then
the 768 MiB held-out limit (use leave-one-limit-out only), then E6 down to
2 scenarios × 3 repeats. **Never cut** the C baseline, grouped splits, or the
pressure class.

---

## 9. Dependencies and environment

- **Host:**
  - Ubuntu 24.04 LTS (kernel 6.8 or newer) — a VM via Lima/UTM on this Mac
    (arm64) or an x86_64 machine;
  - at least 8 vCPU, 16–24 GB RAM, 8 GB swap file, 50 GB disk.
- **System:**
  - Docker Engine 27 or newer, cgroup v2 unified, `native.cgroupdriver=systemd`;
  - `systemctl mask systemd-oomd`;
  - `journalctl -k` readable by the runner (privileged sidecar or host
    service);
  - recorded sysctls and THP setting.
- **Python 3.11** (the repo requires ≥ 3.11 [V]; this Mac has 3.9.6 [V]).
  Existing pins in `requirements/lock.txt`. Add:
  - `redis` (redis-py)
  - `psycopg[binary]`
  - optionally `scikit-learn` calibration utilities (already a dependency)
- **Images** (pin by digest in meta):
  - `redis:7.4` (or `valkey/valkey:8`)
  - `postgres:16`
  - a project `psi-loadgen` image (python:3.11-slim + redis-py + psycopg)
  - the existing `psi-workloads` image for the sampler and synthetic
    workloads

  [A] Verify that each image is available for the chosen architecture.
- **Licenses:**
  - Redis 7.4+ is RSALv2/SSPLv1 (8.x adds AGPLv3) [A], fine for research use
    of the unmodified binary; Valkey is BSD-3.
  - PostgreSQL License (permissive).
  - RocksDB GPLv2/Apache-2.0.
  - Publish only our data and scripts.

---

## 10. Files to change or add [P]

**Modify:**

| File | Change |
|---|---|
| `README.md`, `docs/final_report.md`, `docs/PROJECT_WALKTHROUGH.md`, `docs/project-walkthrough/index.html` | Correct the closed-loop claim, test count, and workload count; new research question; Linux instructions |
| `docs/decisions.md` | D27+ entries: pivot, native Linux, event attribution, feature groups, grouped splits, primary endpoint |
| `workloads/sampler.py` | 10 Hz `memory.events(.local)` fast path → `event` records; `oom.group`, `nprocs`; host `/proc` sampling |
| `src/psi_memory/collector/stream.py` | Route `event`/`host` records to `events.jsonl`/`host.jsonl` |
| `src/psi_memory/workloads/config.py` | `RunSpec` with app, scenario, app_config, loadgen, intended_class, config_cell; registry of apps |
| `src/psi_memory/workloads/runner.py` | Multi-container lifecycle, readiness, watchers, kernel-log capture, outcome attribution, invalidation |
| `src/psi_memory/environment/validate.py`, `probe.py` | Linux checks: swap, oomd, kernel log, `memory.events.local`, arch, sysctls |
| `src/psi_memory/dataset/loader.py` | Reclaim stat fields, `events.max/high`, `events.jsonl` loading |
| `src/psi_memory/dataset/signals.py` | Signal groups U/C/P and normalized signals; forbidden list |
| `src/psi_memory/dataset/splits.py` | `group_key` (config cell), stratification key, multiple partitions |
| `src/psi_memory/dataset/quality.py` | Attribution, censoring, per-label gap gates |
| `src/psi_memory/dataset/builder.py` | `target: oom` path, `events.csv`, multi-horizon labels and masks |
| `src/psi_memory/models/training.py`, `ablation.py` | Classifier factory (LR/RF/XGB), N feature sets, task switch |
| `src/psi_memory/models/lstm.py` | Classification head (BCE + `pos_weight`), GRU option, masked multi-horizon loss |
| `src/psi_memory/models/baselines.py` | Usage-ratio, time-to-limit and PSI-threshold rules |
| `src/psi_memory/evaluation/stats.py` | Paired run-level bootstrap for arbitrary metrics |
| `src/psi_memory/controller/policies.py` | `OomRiskPolicy` |
| `src/psi_memory/cli.py`, `pyproject.toml` | New subcommands and dependencies |

**Add:**

| File | Purpose |
|---|---|
| `apps/redis/{redis.conf.j2, supervisor.sh}`, `apps/postgres/{postgresql.conf.j2, init.sql, queries/*.sql}` | App configs and scenario SQL |
| `loadgen/{redis_load.py, pg_load.py, common.py}`, `docker/Dockerfile.loadgen` | Seeded load generators |
| `src/psi_memory/events/{__init__,watchers,attribution}.py` | Event capture and classification |
| `src/psi_memory/dataset/oom_labels.py` | Labeler (§5.3) |
| `src/psi_memory/models/classifiers.py`, `models/oom_metrics.py` | Classifiers and rare-event metrics |
| `src/psi_memory/evaluation/oom_experiments.py`, `evaluation/oom_closed_loop.py` | E1–E7 runners |
| `configs/{oom_feasibility_redis, collection_redis, collection_postgres, collection_heldout_limit, dataset_oom, models_oom, controller_oom}.yaml` | Experiment configs |
| `scripts/{setup_linux_host.sh, run_tests.sh, record_host_env.sh}` | Linux setup and reproduction |
| `tests/unit/{test_oom_labels, test_event_attribution, test_oom_metrics, test_grouped_splits, test_forbidden_features, test_oom_policy, test_classifier_parity}.py` | Correctness-critical tests |
| `tests/integration/{test_redis_oom_e2e, test_postgres_run_e2e}.py` | Docker-marked end-to-end tests |

---

## 11. Immediate next steps

1. Fix the overclaim in `README.md` and `docs/final_report.md` (§1.2).
2. Provision the Linux environment and run the existing test suite under
   Python 3.11.
3. Implement event capture and attribution (Phase 0c) and verify it on the
   existing synthetic `leak` workload.
4. Run E0 with Redis and evaluate the gate. Only then commit to the full
   matrix.
