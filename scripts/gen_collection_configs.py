"""Generate the v2 collection configs from one parameterization per scenario.

Every scenario's load is expressed relative to the memory limit L (MiB), so
the same mechanism plays out on a comparable time scale at every limit
(e.g. R4 grows by L/150 MiB per second). Usage:

  python scripts/gen_collection_configs.py            # writes configs/collection_*.yaml
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {"interval_s": 1.0, "image": "psi-workloads:latest",
            "loadgen_image": "psi-loadgen:latest", "events_interval_s": 0.1}


def redis_scenarios(L: int, swap_on: bool) -> list[dict]:
    return [
        {"scenario": "R1_steady", "intended_class": "normal", "duration_s": 180,
         "load": {"prefill_mib": round(0.3 * L), "ops_per_s": 3000, "read_frac": 0.8}},
        # maxmemory above the cgroup limit: with swap the dataset settles at
        # 1.2 L (0.2 L swapped, LRU sampling refaults it); without swap the
        # kernel kills first.
        {"scenario": "R2_evict", "intended_class": "pressure" if swap_on else "oom",
         "duration_s": 300,
         "app_config": {"maxmemory": f"{round(1.2 * L)}mb",
                        "maxmemory_policy": "allkeys-lru"},
         "load": {"growth_mib_per_s": round(L / 100, 2), "read_frac": 0.5}},
        # Redis 7 drops RDB page cache after a save, so the pressure source is
        # fork copy-on-write of a large dataset under heavy overwrites
        # (E0b: 0.8 L peaked at 0.93 L; COW adds ~0.13 L per save). Saves
        # start after 90 s so an OOM run has history + horizon before it.
        {"scenario": "R3_fork_cow", "intended_class": "pressure" if swap_on else "oom",
         "duration_s": 300,
         "load": {"prefill_mib": round(0.9 * L), "write_mib_per_s": round(L / 10, 2),
                  "bgsave_every_s": 10, "bgsave_start_s": 90}},
        {"scenario": "R4_growth", "intended_class": "oom",
         "duration_s": 480 if swap_on else 300,
         "load": {"growth_mib_per_s": round(L / 150, 2), "read_frac": 0.3}},
        {"scenario": "R5_burst", "intended_class": "oom", "duration_s": 360,
         "load": {"prefill_mib": round(0.3 * L), "burst_mib": round(0.3 * L),
                  "burst_growth_mib": round(0.05 * L), "burst_s": 5, "hold_s": 10,
                  "idle_s": 10}},
    ]


def postgres_scenarios(L: int, swap_on: bool) -> list[dict]:
    # Calibration round 1: an in-memory sort costs ~125 B per row; size each
    # sorter at ~L/10 so the ramp takes ~200 s to reach the limit.
    sort_rows = int(L * 1024 * 1024 / 10 / 125)
    return [
        {"scenario": "P1_steady", "intended_class": "normal", "duration_s": 180,
         "app_config": {"shared_buffers": f"{L // 4}MB", "max_connections": 100},
         "load": {"table_mib": round(0.25 * L), "clients": 4, "tps": 500}},
        {"scenario": "P2_cache_thrash", "intended_class": "pressure", "duration_s": 300,
         "app_config": {"shared_buffers": f"{L // 8}MB", "max_connections": 100},
         "load": {"table_mib": round(1.5 * L), "clients": 4, "scan_rows": 20000}},
        {"scenario": "P3_workmem", "intended_class": "oom", "duration_s": 360,
         "app_config": {"shared_buffers": f"{L // 8}MB", "max_connections": 100},
         "load": {"work_mem_mb": max(64, L // 2), "sort_rows": sort_rows,
                  "max_clients": 14, "ramp_s": 25, "recovery_wait_s": 10}},
        {"scenario": "P4_conn_ramp", "intended_class": "oom", "duration_s": 300,
         "app_config": {"shared_buffers": f"{L // 8}MB", "max_connections": 200},
         "load": {"temp_buffers_mb": max(8, L // 16), "max_clients": 60, "ramp_s": 8,
                  "recovery_wait_s": 10}},
        {"scenario": "P5_index", "intended_class": "pressure", "duration_s": 360,
         "app_config": {"shared_buffers": f"{L // 8}MB", "max_connections": 100},
         "load": {"table_mib": round(0.7 * L), "mwm_start_mb": max(16, L // 8),
                  "mwm_step_mb": max(8, L // 16), "mwm_max_mb": 2 * L,
                  "parallel_workers": 2}},
    ]


SCENARIOS = {"redis": redis_scenarios, "postgres": postgres_scenarios}


def entries(app: str, limits: list[int], swaps: list[bool], repeats: int,
            scenarios: set[str] | None = None) -> list[dict]:
    out = []
    for L in limits:
        for swap_on in swaps:
            for spec in SCENARIOS[app](L, swap_on):
                if scenarios and spec["scenario"] not in scenarios:
                    continue
                out.append({"app": app, **spec, "repeats": repeats,
                            "memory_limit": f"{L}m",
                            "memory_swap": f"{2 * L if swap_on else L}m"})
    return out


def write(name: str, base_seed: int, parallel: int, runs: list[dict], header: str) -> None:
    path = ROOT / "configs" / f"{name}.yaml"
    body = yaml.safe_dump({"defaults": {"base_seed": base_seed, "parallel": parallel,
                                        **DEFAULTS}, "runs": runs},
                          sort_keys=False, width=100)
    path.write_text(f"# GENERATED by scripts/gen_collection_configs.py — do not edit.\n"
                    f"# {header}\n{body}", encoding="utf-8")
    n = sum(r["repeats"] for r in runs)
    print(f"{path.relative_to(ROOT)}: {n} runs")


def main() -> None:
    swaps = [False, True]
    write("calibration_apps", 4000, 3,
          entries("redis", [512], swaps, 1) + entries("postgres", [512], swaps, 1),
          "Days 3-4 calibration: every scenario once at 512 MiB, swap off/on.")
    write("collection_redis", 5000, 3, entries("redis", [256, 512, 1024], swaps, 2),
          "Main Redis matrix: 5 scenarios x 3 limits x 2 swap x 2 repeats.")
    write("collection_postgres", 6000, 3, entries("postgres", [256, 512, 1024], swaps, 2),
          "Main PostgreSQL matrix: 5 scenarios x 3 limits x 2 swap x 2 repeats.")
    write("collection_heldout_limit", 7000, 3,
          entries("redis", [768], swaps, 1) + entries("postgres", [768], swaps, 1),
          "Held-out 768 MiB limit (cross-limit evaluation only).")


if __name__ == "__main__":
    main()
