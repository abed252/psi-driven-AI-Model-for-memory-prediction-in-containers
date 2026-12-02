"""Seeded Redis load generator for the OOM study scenarios.

Scenarios (memory mechanism in brackets):
  R1_steady   prefill a fixed keyspace, then GET/SET overwrite mix  [stable]
  R2_evict    unbounded new keys; server has maxmemory+LRU          [pinned, evicting]
  R3_fork_cow prefill, overwrite keys, periodic BGSAVE              [fork copy-on-write]
  R4_growth   unbounded new keys + re-reads, no maxmemory           [steady growth -> OOM]
  R5_burst    base keyspace + growing bursts of large values        [transient spikes]

Values are 4000 bytes so each lands in jemalloc's 4 KiB size class. The
generator stops at --duration-s, or when the server has been unreachable
for 15 s (it was OOM-killed and the container is exiting).
"""

from __future__ import annotations

import argparse
import random
import time

import redis

from common import Pacer, Reporter, install_signal_handlers, log, run_until, stopped

MIB = 1024 * 1024
UNREACHABLE_EXIT_S = 15.0


class Client:
    def __init__(self, reporter: Reporter):
        self.reporter = reporter
        self.r = redis.Redis(host="127.0.0.1", port=6379, socket_timeout=10)
        self.unreachable_since = None

    def run(self, fn) -> bool:
        """Execute fn(redis); classify failures. False = give up."""
        try:
            start = time.monotonic()
            n_ops, nbytes = fn(self.r)
            self.reporter.record(n_ops, time.monotonic() - start, nbytes)
            self.unreachable_since = None
            return True
        except redis.exceptions.ResponseError as err:
            self.reporter.error("app_oom" if "OOM" in str(err) else "response")
            return True
        except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError):
            self.reporter.error("connection")
            now = time.monotonic()
            self.unreachable_since = self.unreachable_since or now
            if now - self.unreachable_since > UNREACHABLE_EXIT_S:
                log("server unreachable; stopping")
                return False
            time.sleep(0.5)
            return True


def server_info(r: redis.Redis) -> dict:
    info = r.info("memory")
    persistence = r.info("persistence")
    return {"used_memory": info.get("used_memory"),
            "used_memory_rss": info.get("used_memory_rss"),
            "evicted_keys": r.info("stats").get("evicted_keys"),
            "bgsave_in_progress": persistence.get("rdb_bgsave_in_progress")}


def payload(rng: random.Random, size: int) -> bytes:
    return rng.randbytes(size)


def set_batch(keys, value_fn):
    def fn(r):
        pipe = r.pipeline(transaction=False)
        nbytes = 0
        for key in keys:
            value = value_fn()
            nbytes += len(value)
            pipe.set(key, value)
        pipe.execute()
        return len(keys), nbytes
    return fn


def get_batch(keys):
    def fn(r):
        pipe = r.pipeline(transaction=False)
        for key in keys:
            pipe.get(key)
        pipe.execute()
        return len(keys), 0
    return fn


def prefill(client: Client, rng: random.Random, mib: float, value_bytes: int,
            pipeline: int) -> int:
    n_keys = int(mib * MIB / value_bytes)
    client.reporter.phase = "prefill"
    for start in range(0, n_keys, pipeline):
        if stopped():
            break
        keys = [f"k:{i}" for i in range(start, min(n_keys, start + pipeline))]
        if not client.run(set_batch(keys, lambda: payload(rng, value_bytes))):
            break
    log(f"prefilled {n_keys} keys ({mib:.0f} MiB)")
    return n_keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--duration-s", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--value-bytes", type=int, default=4000)
    parser.add_argument("--pipeline", type=int, default=32)
    parser.add_argument("--prefill-mib", type=float, default=0.0)
    parser.add_argument("--ops-per-s", type=float, default=2000.0)
    parser.add_argument("--read-frac", type=float, default=0.5)
    parser.add_argument("--growth-mib-per-s", type=float, default=2.0)
    parser.add_argument("--write-mib-per-s", type=float, default=4.0)
    parser.add_argument("--bgsave-every-s", type=float, default=20.0)
    parser.add_argument("--bgsave-start-s", type=float, default=0.0,
                        help="no BGSAVE before this many seconds of load")
    parser.add_argument("--burst-mib", type=float, default=64.0)
    parser.add_argument("--burst-growth-mib", type=float, default=0.0)
    parser.add_argument("--burst-value-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--burst-s", type=float, default=5.0)
    parser.add_argument("--hold-s", type=float, default=10.0)
    parser.add_argument("--idle-s", type=float, default=10.0)
    parser.add_argument("--start-delay-s", type=float, default=0.0,
                        help="R5: read-only warm-up before the first burst")
    args = parser.parse_args()

    install_signal_handlers()
    rng = random.Random(args.seed)
    info_client = redis.Redis(host="127.0.0.1", port=6379, socket_timeout=2)
    reporter = Reporter(extra_fn=lambda: server_info(info_client))
    client = Client(reporter)
    reporter.start()
    start = time.monotonic()
    log(f"scenario {args.scenario} seed={args.seed} duration={args.duration_s}s")

    scenario = args.scenario.split("_")[0]
    n_keys = 0
    if args.prefill_mib:
        n_keys = prefill(client, rng, args.prefill_mib, args.value_bytes, args.pipeline)
    reporter.phase = "load"
    ok = True

    if scenario == "R1":
        pacer = Pacer(args.ops_per_s)
        while ok and run_until(args.duration_s, start):
            keys = [f"k:{rng.randrange(max(n_keys, 1))}" for _ in range(args.pipeline)]
            if rng.random() < args.read_frac:
                ok = client.run(get_batch(keys))
            else:
                ok = client.run(set_batch(keys, lambda: payload(rng, args.value_bytes)))
            pacer.wait(args.pipeline)

    elif scenario in ("R2", "R4"):
        pacer = Pacer(args.growth_mib_per_s * MIB)
        next_key = n_keys
        while ok and run_until(args.duration_s, start):
            keys = [f"k:{i}" for i in range(next_key, next_key + args.pipeline)]
            ok = client.run(set_batch(keys, lambda: payload(rng, args.value_bytes)))
            next_key += args.pipeline
            if ok and args.read_frac > 0 and rng.random() < args.read_frac:
                old = [f"k:{rng.randrange(next_key)}" for _ in range(args.pipeline)]
                ok = client.run(get_batch(old))
            pacer.wait(args.pipeline * args.value_bytes)

    elif scenario == "R3":
        pacer = Pacer(args.write_mib_per_s * MIB)
        last_bgsave = time.monotonic()
        while ok and run_until(args.duration_s, start):
            keys = [f"k:{rng.randrange(max(n_keys, 1))}" for _ in range(args.pipeline)]
            ok = client.run(set_batch(keys, lambda: payload(rng, args.value_bytes)))
            if (time.monotonic() - start >= args.bgsave_start_s
                    and time.monotonic() - last_bgsave >= args.bgsave_every_s):
                def bgsave(r):
                    if not r.info("persistence").get("rdb_bgsave_in_progress"):
                        r.bgsave()
                    return 1, 0
                ok = ok and client.run(bgsave)
                last_bgsave = time.monotonic()
            pacer.wait(args.pipeline * args.value_bytes)

    elif scenario == "R5":
        reporter.phase = "warmup"
        warm_end = time.monotonic() + args.start_delay_s
        while ok and time.monotonic() < warm_end and run_until(args.duration_s, start):
            if n_keys:
                keys = [f"k:{rng.randrange(n_keys)}" for _ in range(args.pipeline)]
                ok = client.run(get_batch(keys))
            time.sleep(0.2)
        cycle = 0
        while ok and run_until(args.duration_s, start):
            burst_mib = args.burst_mib + cycle * args.burst_growth_mib
            n_burst = max(1, int(burst_mib * MIB / args.burst_value_bytes))
            reporter.phase = f"burst{cycle}"
            pacer = Pacer(n_burst / max(args.burst_s, 0.1))
            for i in range(n_burst):
                if not (ok and run_until(args.duration_s, start)):
                    break
                ok = client.run(set_batch([f"b:{cycle}:{i}"],
                                          lambda: payload(rng, args.burst_value_bytes)))
                pacer.wait(1)
            reporter.phase = f"hold{cycle}"
            hold_end = time.monotonic() + args.hold_s
            while ok and time.monotonic() < hold_end and run_until(args.duration_s, start):
                keys = [f"b:{cycle}:{rng.randrange(n_burst)}" for _ in range(4)]
                ok = client.run(get_batch(keys))
                time.sleep(0.2)
            if ok:
                ok = client.run(lambda r: (r.delete(*[f"b:{cycle}:{i}"
                                                      for i in range(n_burst)]), 0))
            reporter.phase = f"idle{cycle}"
            idle_end = time.monotonic() + args.idle_s
            while ok and time.monotonic() < idle_end and run_until(args.duration_s, start):
                if n_keys:
                    keys = [f"k:{rng.randrange(n_keys)}" for _ in range(args.pipeline)]
                    ok = client.run(get_batch(keys))
                time.sleep(0.2)
            cycle += 1
    else:
        raise SystemExit(f"unknown scenario {args.scenario!r}")

    reporter.phase = "done"
    reporter.emit()
    log("load generator finished")


if __name__ == "__main__":
    main()
