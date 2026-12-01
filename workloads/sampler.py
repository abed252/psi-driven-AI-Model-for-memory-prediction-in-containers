"""Sidecar sampler: read a container's cgroup v2 memory files at a fixed
interval and emit one JSON line per sample on stdout.

Runs inside a privileged helper container started with --cgroupns=host and
-v /sys/fs/cgroup:/host/cgroup:ro, so the sampling loop pays only local
file reads per tick (no per-sample process spawn from the host). The host
side (psi_memory.collector.stream) captures stdout and persists it.

Output protocol (JSON Lines):
  {"type": "header", ...}    once, describes the sampler configuration
  {"type": "sample", ...}    every tick
  {"type": "event", ...}     when memory.events(.local) counters change
                             (polled every --events-interval-s, if enabled)
  {"type": "host", ...}      every tick with --host: system-wide PSI,
                             meminfo and vmstat (global-OOM detection)
  {"type": "end", "reason": ...}  once, on shutdown / target exit

Missing files are listed in the sample's "missing" array — never zeroed.
Kernel PSI averages are copied as-is; deltas of the cumulative totals are
derived later in feature engineering, not here.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

_stop = False


def _handle_stop(signum, frame):
    global _stop
    _stop = True


def read_scalar(path: str):
    """Returns int bytes, the string 'max', or raises OSError."""
    with open(path) as f:
        value = f.read().strip()
    return value if value == "max" else int(value)


def read_psi(path: str) -> dict:
    psi: dict = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] not in ("some", "full"):
                continue
            fields = dict(token.split("=", 1) for token in parts[1:])
            psi[parts[0]] = {
                "avg10": float(fields["avg10"]),
                "avg60": float(fields["avg60"]),
                "avg300": float(fields["avg300"]),
                "total": int(fields["total"]),
            }
    return psi


def read_keyed(path: str) -> dict:
    with open(path) as f:
        return {k: int(v) for k, v in (line.split() for line in f if line.strip())}


SCALAR_FILES = ["memory.current", "memory.max", "memory.high",
                "memory.swap.current", "memory.swap.max"]
EVENT_FILES = {"memory.events": "events", "memory.events.local": "events_local"}
HOST_MEMINFO_KEYS = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
HOST_VMSTAT_KEYS = ("oom_kill", "pgscan_kswapd", "pgscan_direct", "pswpin",
                    "pswpout", "pgmajfault")


def take_sample(cgroup_dir: str) -> dict:
    sample = {"type": "sample", "mono": time.monotonic(), "wall": time.time(),
              "missing": []}
    for name in SCALAR_FILES:
        key = name.replace("memory.", "").replace(".", "_")
        try:
            sample[key] = read_scalar(os.path.join(cgroup_dir, name))
        except OSError:
            sample[key] = None
            sample["missing"].append(name)
    for name, reader in (("memory.pressure", read_psi),
                         ("memory.events", read_keyed),
                         ("memory.events.local", read_keyed),
                         ("memory.stat", read_keyed)):
        key = name.replace("memory.", "").replace(".", "_")
        try:
            sample[key] = reader(os.path.join(cgroup_dir, name))
        except OSError:
            sample[key] = None
            sample["missing"].append(name)
    try:
        sample["oom_group"] = read_scalar(os.path.join(cgroup_dir, "memory.oom.group"))
    except OSError:
        sample["oom_group"] = None
    try:
        with open(os.path.join(cgroup_dir, "cgroup.procs")) as f:
            sample["nprocs"] = sum(1 for line in f if line.strip())
    except OSError:
        sample["nprocs"] = None
    return sample


def read_events(cgroup_dir: str) -> dict:
    """Current memory.events / memory.events.local counters (missing -> absent)."""
    counters = {}
    for name, key in EVENT_FILES.items():
        try:
            counters[key] = read_keyed(os.path.join(cgroup_dir, name))
        except OSError:
            pass
    return counters


def event_record(previous: dict, current: dict) -> dict | None:
    """An "event" record describing every counter that changed, or None."""
    changed = {}
    for key, counters in current.items():
        before = previous.get(key, {})
        for name, value in counters.items():
            if value != before.get(name, value):
                changed[f"{key}.{name}"] = [before[name], value]
    if not changed:
        return None
    return {"type": "event", "mono": time.monotonic(), "wall": time.time(),
            "changed": changed, "counters": current}


def take_host_sample(proc_dir: str = "/proc") -> dict:
    """System-wide memory state; /proc is not namespaced for these files."""
    host = {"type": "host", "mono": time.monotonic(), "wall": time.time()}
    try:
        host["pressure"] = read_psi(os.path.join(proc_dir, "pressure", "memory"))
    except OSError:
        host["pressure"] = None
    meminfo = {}
    try:
        with open(os.path.join(proc_dir, "meminfo")) as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in HOST_MEMINFO_KEYS:
                    meminfo[key] = int(rest.split()[0]) * 1024
    except OSError:
        pass
    host["meminfo"] = meminfo
    try:
        vmstat = read_keyed(os.path.join(proc_dir, "vmstat"))
        host["vmstat"] = {k: vmstat[k] for k in HOST_VMSTAT_KEYS if k in vmstat}
    except OSError:
        host["vmstat"] = None
    return host


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cgroup-dir", required=True,
                        help="target's cgroup directory as seen by this sidecar")
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--events-interval-s", type=float, default=0.0,
                        help="poll memory.events(.local) this often between "
                             "samples and emit changes; 0 = off")
    parser.add_argument("--host", action="store_true",
                        help="also emit a system-wide 'host' record every tick")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    emit({"type": "header", "cgroup_dir": args.cgroup_dir,
          "interval_s": args.interval_s, "sampler_version": 2,
          "events_interval_s": args.events_interval_s, "host": args.host,
          "mono": time.monotonic(), "wall": time.time()})

    if not os.path.isdir(args.cgroup_dir):
        emit({"type": "end", "reason": "cgroup_dir_not_found"})
        sys.exit(1)

    count = 0
    deadline = time.monotonic()
    reason = "stopped"
    last_events = read_events(args.cgroup_dir) if args.events_interval_s else {}
    while not _stop:
        if not os.path.isdir(args.cgroup_dir):
            reason = "target_exited"
            break
        try:
            if args.events_interval_s:
                current = read_events(args.cgroup_dir)
                record = event_record(last_events, current)
                if record is not None:
                    emit(record)
                if current:
                    last_events = current
            now = time.monotonic()
            if now >= deadline:
                emit(take_sample(args.cgroup_dir))
                if args.host:
                    emit(take_host_sample())
                count += 1
                if args.max_samples and count >= args.max_samples:
                    reason = "max_samples"
                    break
                deadline += args.interval_s
                if deadline <= now:  # fell behind; resynchronize instead of bursting
                    deadline = now
        except OSError:
            # Directory vanished between the isdir check and the reads.
            reason = "target_exited"
            break
        now = time.monotonic()
        wake = deadline
        if args.events_interval_s:
            wake = min(wake, now + args.events_interval_s)
        if wake > now:
            time.sleep(wake - now)

    emit({"type": "end", "reason": reason, "samples": count})


if __name__ == "__main__":
    main()
