"""Merge OOM evidence channels into attributed, confirmed events (D29).

Channels for one run directory:
  events.jsonl         sampler: memory.events(.local) counter changes (10 Hz)
  samples.jsonl        sampler: 1 Hz counters (fallback when events.jsonl absent)
  docker_events.jsonl  `docker events` (oom / die / kill)
  kmsg.jsonl           kernel log lines (oom-kill:..., Killed process ...)

An event is a cluster of kill evidence within CLUSTER_S seconds. It is
*confirmed* when at least two independent channels (sampler, docker,
kernel) agree. Attribution:
  memcg_target  the target's own limit was hit (kernel oom_memcg == target,
                or local `oom` counter grew together with `oom_kill`)
  memcg_parent  the victim was in the target but an ancestor's limit was hit
  global        kernel CONSTRAINT_NONE: host OOM — the run is invalid
`memory.events:max` is never evidence of an OOM.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

CLUSTER_S = 2.0
APP_OOM_PATTERNS = {
    "redis": re.compile(r"OOM command not allowed", re.IGNORECASE),
    "postgres": re.compile(r"ERROR:\s+out of memory", re.IGNORECASE),
}
_KILLED_RE = re.compile(r"Killed process (\d+) \(([^)]*)\)")


@dataclass
class Evidence:
    mono: float
    source: str          # sampler | docker | kernel
    kind: str            # oom_kill | memcg_oom | docker_oom | kernel_kill | global_kill
    detail: dict = field(default_factory=dict)


@dataclass
class OomEvent:
    t_mono: float
    attribution: str
    confirmed: bool
    sources: list[str]
    ts_spread_s: float
    n_kills: int
    victim_pid: int | None = None
    victim_comm: str | None = None
    constraint: str | None = None
    oom_memcg: str | None = None


def parse_oom_kill_line(msg: str) -> dict | None:
    """'oom-kill:constraint=...,oom_memcg=...,task=...,pid=...' -> fields."""
    if "oom-kill:" not in msg:
        return None
    body = msg.split("oom-kill:", 1)[1]
    fields = {}
    for part in body.split(","):
        key, sep, value = part.partition("=")
        if sep:
            fields[key.strip()] = value.strip()
    return fields


def parse_killed_process(msg: str) -> dict | None:
    match = _KILLED_RE.search(msg)
    if not match:
        return None
    return {"pid": int(match.group(1)), "comm": match.group(2),
            "memcg": msg.lstrip().startswith("Memory cgroup out of memory")}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def sampler_evidence(event_records: list[dict]) -> list[Evidence]:
    evidence = []
    for record in event_records:
        changed = record.get("changed", {})
        kills = changed.get("events_local.oom_kill")
        ooms = changed.get("events_local.oom")
        if kills and kills[1] > kills[0]:
            evidence.append(Evidence(record["mono"], "sampler", "oom_kill",
                                     {"n": kills[1] - kills[0],
                                      "local_oom": bool(ooms and ooms[1] > ooms[0])}))
        elif ooms and ooms[1] > ooms[0]:
            evidence.append(Evidence(record["mono"], "sampler", "memcg_oom",
                                     {"n": ooms[1] - ooms[0]}))
    return evidence


def sampler_1hz_evidence(samples: list[dict]) -> list[Evidence]:
    """Coarse fallback from 1 Hz samples (v1 runs without events.jsonl)."""
    evidence, previous = [], None
    for sample in samples:
        if sample.get("type") != "sample":
            continue
        local = sample.get("events_local") or sample.get("events") or {}
        if previous is not None:
            kills = local.get("oom_kill", 0) - previous.get("oom_kill", 0)
            if kills > 0:
                evidence.append(Evidence(sample["mono"], "sampler", "oom_kill",
                                         {"n": kills, "resolution_s": 1.0,
                                          "local_oom": local.get("oom", 0)
                                          > previous.get("oom", 0)}))
        previous = local
    return evidence


def docker_evidence(records: list[dict]) -> list[Evidence]:
    evidence = []
    for record in records:
        if record.get("Action") != "oom":
            continue
        # Shift the receive time back by the delivery delay.
        mono = record["recv_mono"]
        if "timeNano" in record:
            mono -= max(0.0, record["recv_wall"] - record["timeNano"] / 1e9)
        evidence.append(Evidence(mono, "docker", "docker_oom", {}))
    return evidence


def kernel_evidence(records: list[dict], target_cgroup: str) -> tuple[list[Evidence], list[Evidence]]:
    """(evidence for the target, global kills anywhere on the host)."""
    target, global_kills = [], []
    killed = {}
    for record in records:
        info = parse_killed_process(record.get("msg", ""))
        if info:
            killed[info["pid"]] = info
    for record in records:
        fields = parse_oom_kill_line(record.get("msg", ""))
        if not fields:
            continue
        mono = record.get("mono", record.get("recv_mono"))
        constraint = fields.get("constraint")
        pid = int(fields["pid"]) if fields.get("pid", "").isdigit() else None
        detail = {"constraint": constraint, "oom_memcg": fields.get("oom_memcg"),
                  "task_memcg": fields.get("task_memcg"), "pid": pid,
                  "task": fields.get("task"),
                  "victim": killed.get(pid, {}).get("comm")}
        in_target = (fields.get("task_memcg", "").rstrip("/").endswith(target_cgroup)
                     or fields.get("oom_memcg", "").rstrip("/").endswith(target_cgroup))
        if constraint == "CONSTRAINT_NONE":
            global_kills.append(Evidence(mono, "kernel", "global_kill", detail))
            if in_target:
                target.append(Evidence(mono, "kernel", "global_kill", detail))
        elif in_target:
            target.append(Evidence(mono, "kernel", "kernel_kill", detail))
    return target, global_kills


def cluster(evidence: list[Evidence], target_cgroup: str) -> list[OomEvent]:
    events: list[OomEvent] = []
    group: list[Evidence] = []

    def flush() -> None:
        if not group:
            return
        sources = sorted({e.source for e in group})
        kernel = [e for e in group if e.source == "kernel"]
        sampler = [e for e in group if e.source == "sampler"]
        if any(e.kind == "global_kill" for e in kernel):
            attribution = "global"
        elif kernel:
            oom_memcg = (kernel[0].detail.get("oom_memcg") or "").rstrip("/")
            attribution = ("memcg_target" if oom_memcg.endswith(target_cgroup)
                           else "memcg_parent")
        elif any(e.kind == "oom_kill" and not e.detail.get("local_oom") for e in sampler):
            attribution = "memcg_parent"
        else:
            attribution = "memcg_target"
        # Precise time: kernel first, then 10 Hz sampler, then docker.
        by_source = {s: min(e.mono for e in group if e.source == s) for s in sources}
        t = by_source.get("kernel", by_source.get("sampler", by_source.get("docker")))
        n_kills = max(len(kernel),
                      sum(e.detail.get("n", 0) for e in sampler if e.kind == "oom_kill"),
                      1)
        first_kernel = kernel[0].detail if kernel else {}
        events.append(OomEvent(
            t_mono=t, attribution=attribution, confirmed=len(sources) >= 2,
            sources=sources,
            ts_spread_s=max(by_source.values()) - min(by_source.values()),
            n_kills=n_kills,
            victim_pid=first_kernel.get("pid"),
            victim_comm=first_kernel.get("victim") or first_kernel.get("task"),
            constraint=first_kernel.get("constraint"),
            oom_memcg=first_kernel.get("oom_memcg"),
        ))

    for item in sorted(evidence, key=lambda e: e.mono):
        if group and item.mono - group[0].mono > CLUSTER_S:
            flush()
            group = []
        group.append(item)
    flush()
    return events


PRESSURE_MIN_SECONDS = 30


def observed_class(samples: list[dict], n_confirmed_target: int) -> dict:
    """Pre-registered run class: oom / pressure / normal.

    pressure = no confirmed OOM and `memory.events:max` (local) grew during
    at least PRESSURE_MIN_SECONDS sampled seconds. Deliberately PSI-free.
    """
    seconds_at_max, previous = 0, None
    for sample in samples:
        if sample.get("type") != "sample":
            continue
        local = sample.get("events_local") or sample.get("events") or {}
        value = local.get("max")
        if previous is not None and value is not None and value > previous:
            seconds_at_max += 1
        if value is not None:
            previous = value
    if n_confirmed_target:
        cls = "oom"
    elif seconds_at_max >= PRESSURE_MIN_SECONDS:
        cls = "pressure"
    else:
        cls = "normal"
    return {"observed_class": cls, "seconds_with_max_growth": seconds_at_max}


def count_app_oom(app: str | None, *texts: str) -> int:
    pattern = APP_OOM_PATTERNS.get(app or "")
    if pattern is None:
        return 0
    return sum(len(pattern.findall(text)) for text in texts if text)


def attribute_run(run_dir: Path, target_cgroup: str, app: str | None = None) -> dict:
    """Attributed OOM events and validity flags for one run directory."""
    event_records = _read_jsonl(run_dir / "events.jsonl")
    if event_records:
        sampler = sampler_evidence(event_records)
    else:
        sampler = sampler_1hz_evidence(_read_jsonl(run_dir / "samples.jsonl"))
    docker = docker_evidence(_read_jsonl(run_dir / "docker_events.jsonl"))
    kernel, global_kills = kernel_evidence(_read_jsonl(run_dir / "kmsg.jsonl"),
                                           target_cgroup)
    events = cluster(sampler + docker + kernel, target_cgroup)
    app_text = [(run_dir / name).read_text(encoding="utf-8", errors="replace")
                for name in ("app.log", "loadgen.log") if (run_dir / name).exists()]
    invalid = None
    if global_kills:
        invalid = "global_oom"
    elif any(e.attribution == "memcg_target" and not e.confirmed for e in events):
        invalid = "unconfirmed_event"
    n_confirmed = sum(e.confirmed and e.attribution == "memcg_target" for e in events)
    return {
        **observed_class(_read_jsonl(run_dir / "samples.jsonl"), n_confirmed),
        "target_cgroup": target_cgroup,
        "channels": {"sampler_events": bool(event_records),
                     "docker_events": (run_dir / "docker_events.jsonl").exists(),
                     "kernel_log": (run_dir / "kmsg.jsonl").exists()},
        "events": [asdict(e) for e in events],
        "n_confirmed_target": n_confirmed,
        "global_oom_kills": len(global_kills),
        "app_oom_messages": count_app_oom(app, *app_text),
        "invalid_reason": invalid,
    }
