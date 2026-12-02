"""Batch-run configuration: YAML parsing and run-matrix expansion.

An entry is either a synthetic workload (`workload: leak`) or a real
application scenario (`app: redis`, `scenario: R4_growth`). Application
runs start the app container plus a seeded load-generator container.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from psi_memory.common.seed import derive_seed

WORKLOAD_SCRIPTS = {
    "steady": "steady.py",
    "leak": "leak.py",
    "file_burst": "file_burst.py",
    "bursty": "bursty.py",
    "trace_replay": "trace_replay.py",
    "mixed": "mixed.py",
}

APPS = {
    "redis": {"image": "redis:7.4", "loadgen": "redis_load.py",
              "ready": ["redis-cli", "ping"], "env": {}},
    "postgres": {"image": "postgres:16", "loadgen": "pg_load.py",
                 "ready": ["pg_isready", "-U", "postgres", "-h", "127.0.0.1"],
                 "env": {"POSTGRES_HOST_AUTH_METHOD": "trust"}},
}
RUN_CLASSES = ("normal", "pressure", "oom")


@dataclass(frozen=True)
class RunSpec:
    workload: str
    seed: int
    duration_s: float
    interval_s: float          # collector sampling interval
    memory_limit: str          # docker --memory value, e.g. "256m"
    memory_swap: str           # docker --memory-swap value (limit+swap)
    memory_high: str | None    # optional memory.high written via sidecar
    params: dict = field(default_factory=dict)
    entry_index: int = 0
    repeat_index: int = 0
    app: str | None = None             # None = synthetic workload
    scenario: str | None = None
    intended_class: str | None = None
    app_config: dict = field(default_factory=dict)   # app server flags
    load: dict = field(default_factory=dict)         # load-generator params

    def workload_args(self) -> list[str]:
        """CLI arguments for the workload script inside the container."""
        args = ["--duration-s", str(self.duration_s), "--seed", str(self.seed)]
        for key, value in sorted(self.params.items()):
            args.extend([f"--{key.replace('_', '-')}", str(value)])
        return args

    def loadgen_args(self) -> list[str]:
        args = ["--duration-s", str(self.duration_s), "--seed", str(self.seed)]
        for key, value in sorted(self.load.items()):
            args.extend([f"--{key.replace('_', '-')}", str(value)])
        return args

    def app_args(self) -> list[str]:
        args = []
        for key, value in sorted(self.app_config.items()):
            args.extend([f"--{key.replace('_', '-')}", str(value)])
        return args

    @property
    def config_cell(self) -> str:
        """Identity of the configuration, shared by all repeats of it."""
        knobs = json.dumps({"params": self.params, "app_config": self.app_config,
                            "load": self.load, "high": self.memory_high},
                           sort_keys=True)
        digest = hashlib.sha1(knobs.encode()).hexdigest()[:8]
        return (f"{self.app or 'synthetic'}|{self.scenario or self.workload}|"
                f"{self.memory_limit}|{self.memory_swap}|{digest}")


@dataclass
class BatchConfig:
    base_seed: int
    interval_s: float
    image: str
    runs: list[RunSpec]
    name: str = "batch"
    loadgen_image: str = "psi-loadgen:latest"
    events_interval_s: float = 0.1
    parallel: int = 1


def _expand_entry(entry: dict, entry_index: int, base_seed: int,
                  default_interval: float, path: Path) -> list[RunSpec]:
    app = entry.get("app")
    workload = entry.get("workload")
    if app is not None:
        if app not in APPS:
            raise ValueError(f"{path}: runs[{entry_index}]: unknown app {app!r} "
                             f"(expected one of {sorted(APPS)})")
        if not entry.get("scenario"):
            raise ValueError(f"{path}: runs[{entry_index}]: app runs need 'scenario'")
        workload = f"{app}_{entry['scenario']}"
    elif workload not in WORKLOAD_SCRIPTS:
        raise ValueError(
            f"{path}: runs[{entry_index}]: unknown workload {workload!r} "
            f"(expected one of {sorted(WORKLOAD_SCRIPTS)})"
        )
    for field_name in ("duration_s", "memory_limit", "memory_swap"):
        if field_name not in entry:
            raise ValueError(f"{path}: runs[{entry_index}]: missing {field_name!r}")
    intended = entry.get("intended_class")
    if intended is not None and intended not in RUN_CLASSES:
        raise ValueError(f"{path}: runs[{entry_index}]: intended_class must be "
                         f"one of {RUN_CLASSES}")
    specs = []
    for repeat in range(int(entry.get("repeats", 1))):
        specs.append(RunSpec(
            workload=workload,
            seed=derive_seed(base_seed, workload, entry_index, repeat) % 2**31,
            duration_s=float(entry["duration_s"]),
            interval_s=float(entry.get("interval_s", default_interval)),
            memory_limit=str(entry["memory_limit"]),
            memory_swap=str(entry["memory_swap"]),
            memory_high=entry.get("memory_high"),
            params=dict(entry.get("params", {})),
            entry_index=entry_index,
            repeat_index=repeat,
            app=app,
            scenario=entry.get("scenario"),
            intended_class=intended,
            app_config=dict(entry.get("app_config", {})),
            load=dict(entry.get("load", {})),
        ))
    return specs


def load_batch_config(path: Path) -> BatchConfig:
    """Parse a batch YAML file and expand repeats into concrete RunSpecs.

    Every repeat gets an independent, deterministically derived seed, so a
    config file fully determines the whole batch.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "runs" not in raw:
        raise ValueError(f"{path}: expected a mapping with a 'runs' list")
    defaults = raw.get("defaults", {})
    base_seed = int(defaults.get("base_seed", 42))
    default_interval = float(defaults.get("interval_s", 1.0))

    specs: list[RunSpec] = []
    for entry_index, entry in enumerate(raw["runs"]):
        specs.extend(_expand_entry(entry, entry_index, base_seed,
                                   default_interval, path))
    return BatchConfig(
        base_seed=base_seed, interval_s=default_interval,
        image=defaults.get("image", "psi-workloads:latest"), runs=specs,
        name=path.stem,
        loadgen_image=defaults.get("loadgen_image", "psi-loadgen:latest"),
        events_interval_s=float(defaults.get("events_interval_s", 0.1)),
        parallel=int(defaults.get("parallel", 1)),
    )
