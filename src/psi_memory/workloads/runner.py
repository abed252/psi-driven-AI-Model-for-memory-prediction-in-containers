"""Batch runner: execute workload runs and collect their metrics.

For each RunSpec it starts the OOM evidence watchers (docker events, kernel
log), the target container (a synthetic workload, or a real application plus
a seeded load generator), attaches the sampler sidecar, waits for completion
or timeout, attributes OOM events, and writes data/raw/<run_id>/:

  samples.jsonl  1 Hz cgroup metrics          events.jsonl  memory.events changes
  host.jsonl     system-wide memory state     docker_events.jsonl, kmsg.jsonl
  workload.log | app.log, loadgen.log, loadgen.jsonl      meta.json

The target's main process never runs as PID 1: a shell keeps the cgroup
alive for a few seconds after an OOM kill so final counters stay readable.
Runs are never merged: one directory per run, one metadata record per run.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from psi_memory.collector.stream import collect_to_file
from psi_memory.environment import probe
from psi_memory.environment.docker_cli import run_docker
from psi_memory.events.attribution import attribute_run
from psi_memory.events.watchers import DockerEventsWatcher, KmsgWatcher
from psi_memory.workloads.config import APPS, WORKLOAD_SCRIPTS, BatchConfig, RunSpec

log = logging.getLogger(__name__)

RUN_TIMEOUT_GRACE_S = 45  # extra wall time beyond duration_s before force-stop
KEEPALIVE_S = 3           # cgroup lifetime after the main process exits
APP_READY_TIMEOUT_S = 90
MIN_FREE_DISK_GB = 5.0
REPO_ROOT = Path(__file__).resolve().parents[3]


def latest_validation_id(reports_dir: Path = Path("artifacts/reports")) -> str | None:
    """The validation_id of the most recent environment report, if any."""
    reports = sorted(reports_dir.glob("env_validation_*.json"))
    if not reports:
        return None
    try:
        return json.loads(reports[-1].read_text(encoding="utf-8"))["validation_id"]
    except (json.JSONDecodeError, KeyError):
        return None


def image_digest(image: str) -> str:
    return run_docker("image", "inspect", "--format", "{{.Id}}", image).stdout.strip()


def _wait_for_exit(container_name: str, timeout_s: float) -> bool:
    """Poll until the container stops. Returns False if it had to be killed.

    Transient daemon stalls (docker inspect hanging under heavy memory
    pressure in the VM) must not kill a multi-hour batch: timeouts here are
    logged and retried until the run's own deadline expires.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            proc = run_docker("inspect", "-f", "{{.State.Running}}",
                              container_name, check=False, timeout=30)
        except subprocess.TimeoutExpired:
            log.warning("docker inspect stalled for %s; retrying", container_name)
            time.sleep(5.0)
            continue
        if proc.returncode != 0 or proc.stdout.strip() != "true":
            return True
        time.sleep(1.0)
    log.warning("%s exceeded timeout, stopping it", container_name)
    _force_remove(container_name, stop_first=True)
    return False


def _force_remove(container_name: str, stop_first: bool = False) -> None:
    """Best-effort stop/remove that survives daemon stalls."""
    for attempt in range(3):
        try:
            if stop_first:
                run_docker("stop", "-t", "5", container_name, check=False,
                           timeout=60)
            run_docker("rm", "-f", "-v", container_name, check=False, timeout=60)
            return
        except subprocess.TimeoutExpired:
            log.warning("docker stop/rm stalled for %s (attempt %d)",
                        container_name, attempt + 1)
            time.sleep(10.0)


def _running(container_name: str) -> bool:
    try:
        proc = run_docker("inspect", "-f", "{{.State.Running}}", container_name,
                          check=False, timeout=30)
    except subprocess.TimeoutExpired:
        return True
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def keepalive_command(argv: list[str]) -> list[str]:
    """Run argv as a child of sh, which lingers after it exits (or is killed)."""
    return ["sh", "-c", f'"$@"; rc=$?; sleep {KEEPALIVE_S}; exit $rc', "sh", *argv]


def _wait_ready(container: str, probe_cmd: list[str]) -> float:
    start = time.monotonic()
    while time.monotonic() - start < APP_READY_TIMEOUT_S:
        proc = run_docker("exec", container, *probe_cmd, check=False, timeout=30)
        if proc.returncode == 0:
            return time.monotonic() - start
        if not _running(container):
            raise RuntimeError(f"{container} exited before becoming ready")
        time.sleep(1.0)
    raise RuntimeError(f"{container} not ready after {APP_READY_TIMEOUT_S}s")


def _start_watchers(out_dir: Path, target_name: str, image: str, run_id: str):
    docker_watch = DockerEventsWatcher(target_name, out_dir / "docker_events.jsonl")
    kmsg_watch = KmsgWatcher(out_dir / "kmsg.jsonl", image, f"psi-kmsg-{run_id}")
    docker_watch.start()
    kmsg_watch.start()
    return docker_watch, kmsg_watch


def _start_collector(cid: str, out_dir: Path, spec: RunSpec, image: str,
                     run_id: str, events_interval_s: float):
    summary: dict = {}
    thread = threading.Thread(
        target=lambda: summary.update(collect_to_file(
            cid, out_dir / "samples.jsonl", spec.interval_s, image=image,
            sidecar_name=f"psi-col-{run_id}",
            events_interval_s=events_interval_s, host=True,
        )),
        daemon=True,
    )
    thread.start()
    return thread, summary


def _stop_collector(thread: threading.Thread, run_id: str) -> None:
    # The sampler notices the cgroup vanish and ends on its own.
    thread.join(timeout=30)
    if thread.is_alive():
        run_docker("rm", "-f", f"psi-col-{run_id}", check=False)
        thread.join(timeout=15)


def execute_run(
    spec: RunSpec,
    data_dir: Path,
    image: str,
    validation_id: str | None,
    loadgen_image: str = "psi-loadgen:latest",
    events_interval_s: float = 0.1,
) -> dict:
    """Execute one run end-to-end; returns the metadata record."""
    run_id = (f"{spec.workload}-{time.strftime('%Y%m%d-%H%M%S')}-"
              f"{uuid.uuid4().hex[:6]}")
    out_dir = data_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    container = f"psi-run-{run_id}"
    started_wall = time.time()
    log.info("run %s: workload=%s seed=%d limit=%s swap=%s",
             run_id, spec.workload, spec.seed, spec.memory_limit, spec.memory_swap)

    docker_watch, kmsg_watch = _start_watchers(out_dir, container, image, run_id)
    extra: dict = {}
    collector_summary: dict = {}
    state: dict = {}
    try:
        if spec.app:
            app = APPS[spec.app]
            run_docker(
                "run", "-d", "--name", container,
                "--memory", spec.memory_limit, "--memory-swap", spec.memory_swap,
                *[arg for key, value in app["env"].items()
                  for arg in ("-e", f"{key}={value}")],
                "-v", f"{REPO_ROOT / 'apps' / spec.app}:/psi:ro",
                app["image"], "sh", "/psi/run.sh", *spec.app_args(),
            )
        else:
            run_docker(
                "run", "-d", "--name", container,
                "--memory", spec.memory_limit, "--memory-swap", spec.memory_swap,
                image, *keepalive_command(
                    ["python", f"/app/{WORKLOAD_SCRIPTS[spec.workload]}",
                     *spec.workload_args()]),
            )
        cid = probe.container_id(container)
        if spec.memory_high:
            probe.sidecar_write_memory_high(container, spec.memory_high)
        collector, collector_summary = _start_collector(
            cid, out_dir, spec, image, run_id, events_interval_s)

        if spec.app:
            extra = _drive_app(spec, container, loadgen_image, run_id, out_dir)
            completed = extra.pop("completed")
        else:
            completed = _wait_for_exit(container,
                                       spec.duration_s + RUN_TIMEOUT_GRACE_S)
        _stop_collector(collector, run_id)
        state = json.loads(
            run_docker("inspect", "-f", "{{json .State}}", container).stdout
        )
        log_name = "app.log" if spec.app else "workload.log"
        logs = run_docker("logs", container, check=False)
        (out_dir / log_name).write_text(logs.stdout + logs.stderr, encoding="utf-8")
    finally:
        _force_remove(container)
        docker_watch.stop()
        kmsg_watch.stop()

    attribution = attribute_run(out_dir, probe.cgroup_relpath(cid), spec.app)
    last_events = _last_sample_events(out_dir / "samples.jsonl")
    meta = {
        "run_id": run_id,
        "workload": spec.workload,
        "app": spec.app,
        "scenario": spec.scenario,
        "intended_class": spec.intended_class,
        "config_cell": spec.config_cell,
        "params": spec.params,
        "app_config": spec.app_config,
        "load": spec.load,
        "workload_args": spec.loadgen_args() if spec.app else spec.workload_args(),
        "seed": spec.seed,
        "image": APPS[spec.app]["image"] if spec.app else image,
        "image_digest": image_digest(APPS[spec.app]["image"] if spec.app else image),
        "sampler_image_digest": image_digest(image),
        "memory_limit": spec.memory_limit,
        "memory_swap": spec.memory_swap,
        "memory_high": spec.memory_high,
        "duration_s": spec.duration_s,
        "started_wall": started_wall,
        "finished_wall": time.time(),
        "docker_started_at": state.get("StartedAt"),
        "docker_finished_at": state.get("FinishedAt"),
        "exit_code": state.get("ExitCode"),
        "completed_within_timeout": completed,
        "oom_killed_flag": bool(state.get("OOMKilled")),
        "final_memory_events": last_events,
        "oom_observed": bool(state.get("OOMKilled"))
                         or bool(last_events and last_events.get("oom_kill", 0) > 0)
                         or attribution["n_confirmed_target"] > 0,
        "attribution": attribution,
        "observed_class": attribution["observed_class"],
        "collector": {"interval_s": spec.interval_s, **collector_summary},
        "env_validation_id": validation_id,
        "spec": asdict(spec),
        **extra,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("run %s: exit=%s class=%s confirmed_ooms=%d samples=%s", run_id,
             meta["exit_code"], meta["observed_class"],
             attribution["n_confirmed_target"], collector_summary.get("samples"))
    return meta


def _drive_app(spec: RunSpec, container: str, loadgen_image: str, run_id: str,
               out_dir: Path) -> dict:
    """Wait for the app, run the load generator, stop the app afterwards."""
    app = APPS[spec.app]
    ready_s = _wait_ready(container, app["ready"])
    loadgen = f"psi-lg-{run_id}"
    load_started_mono = time.monotonic()
    run_docker(
        "run", "-d", "--name", loadgen, "--network", f"container:{container}",
        loadgen_image, "python", f"/lg/{app['loadgen']}", "--scenario",
        spec.scenario, *spec.loadgen_args(),
    )
    completed = True
    try:
        deadline = time.monotonic() + spec.duration_s + RUN_TIMEOUT_GRACE_S
        app_exited_at = None
        while time.monotonic() < deadline:
            if not _running(loadgen):
                break
            if app_exited_at is None and not _running(container):
                app_exited_at = time.monotonic()
            if app_exited_at is not None and time.monotonic() - app_exited_at > 10:
                break
            time.sleep(1.0)
        else:
            completed = False
        logs = run_docker("logs", loadgen, check=False)
        (out_dir / "loadgen.jsonl").write_text(logs.stdout, encoding="utf-8")
        (out_dir / "loadgen.log").write_text(logs.stderr, encoding="utf-8")
        loadgen_state = json.loads(run_docker(
            "inspect", "-f", "{{json .State}}", loadgen, check=False).stdout or "{}")
    finally:
        _force_remove(loadgen, stop_first=True)
    if _running(container):
        run_docker("stop", "-t", "10", container, check=False, timeout=60)
    return {"completed": completed, "app_ready_s": ready_s,
            "load_started_mono": load_started_mono,
            "loadgen_exit_code": loadgen_state.get("ExitCode"),
            "loadgen_image_digest": image_digest(loadgen_image)}


def _last_sample_events(samples_path: Path) -> dict | None:
    """memory.events counters from the last collected sample, if any."""
    if not samples_path.exists():
        return None
    events = None
    with open(samples_path, encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("type") == "sample" and record.get("events") is not None:
                events = record["events"]
    return events


def _run_key(spec: RunSpec) -> str:
    return f"{spec.entry_index}-{spec.repeat_index}"


def execute_batch(config: BatchConfig, data_dir: Path = Path("data/raw")) -> list[dict]:
    """Execute every run in a batch; resumable, optionally parallel.

    Finished runs are appended to data_dir/progress_<config name>.jsonl; a
    re-run of the same config skips them, so an interrupted overnight batch
    continues where it stopped.
    """
    validation_id = latest_validation_id()
    if validation_id is None:
        log.warning("no environment validation report found — "
                    "run psi-validate-env first; recording env_validation_id=null")
    data_dir.mkdir(parents=True, exist_ok=True)
    progress_path = data_dir / f"progress_{config.name}.jsonl"
    done: dict[str, str] = {}
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done[record["key"]] = record["run_id"]
    pending = [s for s in config.runs if _run_key(s) not in done]
    if done:
        log.info("resuming %s: %d done, %d pending", config.name, len(done),
                 len(pending))
    lock = threading.Lock()
    metas: list[dict] = []

    def run_one(spec: RunSpec) -> dict | None:
        free_gb = shutil.disk_usage(data_dir).free / 2**30
        if free_gb < MIN_FREE_DISK_GB:
            # A full disk corrupts runs silently (PostgreSQL WAL, RDB files).
            log.error("only %.1f GiB free; skipping run (entry=%d repeat=%d)",
                      free_gb, spec.entry_index, spec.repeat_index)
            return None
        try:
            meta = execute_run(spec, data_dir, config.image, validation_id,
                               loadgen_image=config.loadgen_image,
                               events_interval_s=config.events_interval_s)
        except KeyboardInterrupt:
            raise
        except Exception:
            # One bad run (docker stall, transient error) must never lose the
            # rest of an overnight batch — log it in full and continue.
            log.exception("run failed (workload=%s entry=%d repeat=%d); continuing",
                          spec.workload, spec.entry_index, spec.repeat_index)
            return None
        with lock:
            with open(progress_path, "a", encoding="utf-8") as progress:
                progress.write(json.dumps({"key": _run_key(spec),
                                           "run_id": meta["run_id"]}) + "\n")
        return meta

    try:
        if config.parallel <= 1:
            for spec in pending:
                meta = run_one(spec)
                if meta is not None:
                    metas.append(meta)
        else:
            with ThreadPoolExecutor(max_workers=config.parallel) as pool:
                futures = [pool.submit(run_one, spec) for spec in pending]
                for future in as_completed(futures):
                    meta = future.result()
                    if meta is not None:
                        metas.append(meta)
    except KeyboardInterrupt:
        log.warning("batch interrupted; writing manifest for completed runs")
    all_run_ids = list(done.values()) + [m["run_id"] for m in metas]
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": config.name,
        "image": config.image,
        "base_seed": config.base_seed,
        "run_ids": all_run_ids,
    }
    manifest_path = data_dir / f"batch_{config.name}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("batch complete: %d/%d runs, manifest %s",
             len(all_run_ids), len(config.runs), manifest_path)
    return metas
