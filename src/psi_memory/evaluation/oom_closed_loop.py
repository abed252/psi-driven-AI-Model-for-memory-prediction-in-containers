"""E6 — can OOM warnings prevent OOM kills without excessive memory?

Each session starts a fresh application container + seeded load generator
(same scenario, same seed per repeat across policies), attaches the
controller in LIVE mode, and scores the outcome:

  oom_events         confirmed memcg_target OOM kills (D29 attribution)
  extra_mib_s        integral of (applied limit - base limit)+ over time
  peak_limit_mib     highest applied limit
  unneeded_boost_s   seconds boosted while usage stayed below the base limit
  false_interventions boost episodes during which usage never exceeded base
  p99_ms_median      median of the load generator's per-second p99 latency
  client_errors      load-generator errors (connection / query / app OOM)

Policies (pre-registered): none (fixed at base), fixed_plus25 (static
+25 %), usage_rule, ml_C, ml_CP — the last three are oom_risk policies that
differ only in their scorer artifact.
"""

from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from psi_memory.controller.loop import run_live
from psi_memory.environment import probe
from psi_memory.environment.docker_cli import run_docker
from psi_memory.events.attribution import attribute_run
from psi_memory.events.watchers import DockerEventsWatcher, KmsgWatcher
from psi_memory.workloads.config import APPS, RunSpec
from psi_memory.workloads.runner import REPO_ROOT, _force_remove, _running, _wait_ready

log = logging.getLogger(__name__)
MIB = 1024 * 1024


def _session_outcome(session_dir: Path, base_mib: float, interval_s: float) -> dict:
    decisions = [json.loads(line) for line in
                 (session_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    limits, usage = [], []
    for d in decisions:
        raw = d["observed"]["memory_max"]
        limits.append(raw / MIB if isinstance(raw, int) else base_mib)
        usage.append(d["observed"]["current_mib"])
    limits_arr, usage_arr = np.asarray(limits), np.asarray(usage)
    boosted = limits_arr > base_mib + 0.5
    episodes, current = [], []
    for is_boosted, used in zip(boosted, usage_arr):
        if is_boosted:
            current.append(used)
        elif current:
            episodes.append(current)
            current = []
    if current:
        episodes.append(current)
    loadgen = []
    path = session_dir / "loadgen.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                loadgen.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    p99 = [r["p99_ms"] for r in loadgen if r.get("p99_ms") is not None]
    errors = sum(sum(r.get("errors", {}).values()) for r in loadgen)
    active = [r for r in loadgen if r.get("phase") not in ("init", "prefill", "setup", "done")]
    return {
        "steps": len(decisions),
        "extra_mib_s": float(np.clip(limits_arr - base_mib, 0, None).sum() * interval_s),
        "peak_limit_mib": float(limits_arr.max()) if len(limits_arr) else base_mib,
        "mean_limit_mib": float(limits_arr.mean()) if len(limits_arr) else base_mib,
        "unneeded_boost_s": float((boosted & (usage_arr < base_mib)).sum() * interval_s),
        "boost_episodes": len(episodes),
        "false_interventions": sum(1 for ep in episodes if max(ep) <= base_mib),
        "p99_ms_median": float(np.median(p99)) if p99 else None,
        "client_errors": int(errors),
        "availability": (sum(1 for r in active if r.get("ops", 0) > 0) / len(active)
                         if active else None),
    }


def run_session(spec: RunSpec, policy: str, controller_config: dict,
                artifact: Path | None, out_root: Path, loadgen_image: str,
                sampler_image: str) -> dict:
    app = APPS[spec.app]
    tag = uuid.uuid4().hex[:6]
    container, loadgen = f"psi-e6-{tag}", f"psi-e6lg-{tag}"
    staging = out_root / f"_staging-{tag}"
    staging.mkdir(parents=True, exist_ok=True)
    docker_watch = DockerEventsWatcher(container, staging / "docker_events.jsonl")
    kmsg_watch = KmsgWatcher(staging / "kmsg.jsonl", sampler_image, f"psi-e6k-{tag}")
    docker_watch.start()
    kmsg_watch.start()
    base_mib = float(spec.memory_limit.rstrip("m"))
    swap_on = spec.memory_swap != spec.memory_limit
    config = copy.deepcopy(controller_config)
    config.setdefault("controller", {}).update(
        swap_factor=2.0 if swap_on else 1.0, events_interval_s=0.1)
    # The usage floor would make even the "none" baseline follow usage
    # upward; E6 policies are bounded to [base, 1.5 x base] instead.
    config.setdefault("safety", {}).update(
        max_limit_mib=base_mib * 1.5, min_limit_mib=base_mib,
        max_step_up_mib=base_mib * 0.25 + 1, max_step_down_mib=base_mib * 0.25 + 1,
        enforce_usage_floor=False)
    mode = "oom_risk" if artifact is not None else "fixed"
    if mode == "fixed":
        config["fixed"] = {"limit_mib": base_mib * (1.25 if policy == "fixed_plus25" else 1.0)}
    summary, outcome = {}, {}
    try:
        run_docker("run", "-d", "--name", container,
                   "--memory", spec.memory_limit, "--memory-swap", spec.memory_swap,
                   *[a for k, v in app["env"].items() for a in ("-e", f"{k}={v}")],
                   "-v", f"{REPO_ROOT / 'apps' / spec.app}:/psi:ro",
                   app["image"], "sh", "/psi/run.sh", *spec.app_args())
        _wait_ready(container, app["ready"])
        run_docker("run", "-d", "--name", loadgen, "--network", f"container:{container}",
                   loadgen_image, "python", f"/lg/{app['loadgen']}", "--scenario",
                   spec.scenario, *spec.loadgen_args())
        summary = run_live(container, mode, config, duration_s=spec.duration_s,
                           live=True, model_artifact=artifact, out_root=out_root)
        session_dir = out_root / summary["session_id"]
        logs = run_docker("logs", loadgen, check=False)
        (session_dir / "loadgen.jsonl").write_text(logs.stdout, encoding="utf-8")
        app_logs = run_docker("logs", container, check=False)
        (session_dir / "app.log").write_text(app_logs.stdout + app_logs.stderr,
                                             encoding="utf-8")
    finally:
        _force_remove(loadgen, stop_first=True)
        if _running(container):
            run_docker("stop", "-t", "5", container, check=False, timeout=60)
        _force_remove(container)
        docker_watch.stop()
        kmsg_watch.stop()
    session_dir = out_root / summary["session_id"]
    for name in ("docker_events.jsonl", "kmsg.jsonl"):
        (staging / name).replace(session_dir / name)
    staging.rmdir()
    attribution = attribute_run(session_dir, probe.cgroup_relpath(summary["cid"]), spec.app)
    outcome = _session_outcome(session_dir, base_mib, 1.0)
    record = {"session": summary["session_id"], "scenario": spec.scenario, "app": spec.app,
              "policy": policy, "repeat": spec.repeat_index, "seed": spec.seed,
              "memory_limit": spec.memory_limit, "memory_swap": spec.memory_swap,
              "artifact": str(artifact) if artifact else None,
              "oom_events": attribution["n_confirmed_target"],
              "attribution_invalid": attribution["invalid_reason"],
              "writes": summary.get("writes"), "failed_writes": summary.get("failed_writes"),
              **outcome}
    (session_dir / "outcome.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def run_e6(specs: list[RunSpec], policies: dict[str, Path | None], controller_config: dict,
           out_root: Path, metrics_path: Path, parallel: int = 2,
           loadgen_image: str = "psi-loadgen:latest",
           sampler_image: str = "psi-workloads:latest") -> dict:
    """Every (spec, policy) once; resumable via out_root/session_index.jsonl."""
    out_root.mkdir(parents=True, exist_ok=True)
    index_path = out_root / "session_index.jsonl"
    done = {}
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done[(record["scenario"], record["policy"], record["repeat"])] = record
    jobs = [(spec, policy, artifact) for spec in specs
            for policy, artifact in policies.items()
            if (spec.scenario, policy, spec.repeat_index) not in done]
    log.info("E6: %d sessions done, %d to run", len(done), len(jobs))

    def job(args):
        spec, policy, artifact = args
        try:
            record = run_session(spec, policy, controller_config, artifact, out_root,
                                 loadgen_image, sampler_image)
        except Exception:
            log.exception("E6 session failed: %s %s r%d", spec.scenario, policy,
                          spec.repeat_index)
            return None
        with open(index_path, "a", encoding="utf-8") as index:
            index.write(json.dumps(record) + "\n")
        log.info("E6 %s %s r%d: ooms=%d extra=%.0f MiB*s", spec.scenario, policy,
                 spec.repeat_index, record["oom_events"], record["extra_mib_s"])
        return record

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        records = [r for r in pool.map(job, jobs) if r is not None]
    sessions = list(done.values()) + records
    report = {"experiment": "E6_closed_loop", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "policies": {k: str(v) if v else None for k, v in policies.items()},
              "sessions": sessions, "summary": summarize_e6(sessions)}
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def summarize_e6(sessions: list[dict]) -> list[dict]:
    rows = []
    keys = sorted({(s["scenario"], s["policy"]) for s in sessions})
    for scenario, policy in keys:
        sel = [s for s in sessions if (s["scenario"], s["policy"]) == (scenario, policy)
               and not s.get("attribution_invalid")]
        if not sel:
            continue

        def mean(key):
            values = [s[key] for s in sel if s.get(key) is not None]
            return float(np.mean(values)) if values else None

        rows.append({"scenario": scenario, "policy": policy, "sessions": len(sel),
                     "sessions_with_oom": sum(1 for s in sel if s["oom_events"] > 0),
                     "oom_events_total": sum(s["oom_events"] for s in sel),
                     "extra_mib_s_mean": mean("extra_mib_s"),
                     "peak_limit_mib_mean": mean("peak_limit_mib"),
                     "false_interventions_mean": mean("false_interventions"),
                     "unneeded_boost_s_mean": mean("unneeded_boost_s"),
                     "p99_ms_median_mean": mean("p99_ms_median"),
                     "client_errors_mean": mean("client_errors"),
                     "availability_mean": mean("availability")})
    return rows
