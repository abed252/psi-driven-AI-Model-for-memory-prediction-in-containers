"""Seeded PostgreSQL load generator for the OOM study scenarios.

Scenarios (memory mechanism in brackets):
  P1_steady       OLTP mix on a table that fits in memory          [stable]
  P2_cache_thrash range scans over a table larger than the limit   [page-cache churn]
  P3_workmem      ramp of concurrent large in-memory sorts          [per-query work_mem]
  P4_conn_ramp    ramp of sessions each filling temp_buffers        [per-backend memory]
  P5_index        CREATE INDEX with a growing maintenance_work_mem  [maintenance memory]

When a backend is OOM-killed, the postmaster restarts all sessions (crash
recovery) and the container survives; clients reconnect and the ramp starts
again, so one run can contain several OOM events. The generator stops at
--duration-s or after the server has been unreachable for 30 s.
"""

from __future__ import annotations

import argparse
import random
import threading
import time

import psycopg

from common import Pacer, Reporter, install_signal_handlers, log, run_until, stopped

DSN = "host=127.0.0.1 user=postgres dbname=postgres connect_timeout=5"
UNREACHABLE_EXIT_S = 30.0
ROW_BYTES = 260  # approx. heap bytes per accounts row (int, int, char(200) + header)


class Session:
    """One connection that survives server crash-recovery by reconnecting."""

    def __init__(self, reporter: Reporter, setup_sql: tuple[str, ...] = ()):
        self.reporter = reporter
        self.setup_sql = setup_sql
        self.conn = None
        self.unreachable_since = None
        self.generation = 0  # increments on every reconnect

    def _connect(self) -> None:
        self.conn = psycopg.connect(DSN, autocommit=True)
        for sql in self.setup_sql:
            self.conn.execute(sql)
        self.generation += 1

    def execute(self, sql: str, params=None, n_ops: int = 1, strict: bool = False) -> bool:
        """Run one statement; False = server gone for good.

        strict=True (setup statements) re-raises any error: a scenario whose
        setup failed must abort, not silently run against an empty database.
        """
        try:
            if self.conn is None or self.conn.closed:
                self._connect()
            start = time.monotonic()
            cursor = self.conn.execute(sql, params)
            if cursor.description is not None:
                cursor.fetchall()
            self.reporter.record(n_ops, time.monotonic() - start)
            self.unreachable_since = None
            return True
        except psycopg.errors.OutOfMemory:
            if strict:
                raise
            self.reporter.error("app_oom")
            return True
        except psycopg.Error as err:
            if strict:
                raise
            kind = "connection" if isinstance(err, psycopg.OperationalError) else "query"
            self.reporter.error(kind)
            try:
                if self.conn is not None:
                    self.conn.close()
            except psycopg.Error:
                pass
            self.conn = None
            now = time.monotonic()
            self.unreachable_since = self.unreachable_since or now
            if now - self.unreachable_since > UNREACHABLE_EXIT_S:
                log("server unreachable; stopping")
                return False
            time.sleep(1.0)
            return True

    def close(self) -> None:
        try:
            if self.conn is not None:
                self.conn.close()
        except psycopg.Error:
            pass


def create_table(session: Session, table_mib: float) -> int:
    rows = int(table_mib * 1024 * 1024 / ROW_BYTES)
    session.execute("DROP TABLE IF EXISTS accounts", strict=True)
    session.execute("CREATE TABLE accounts (id int, bal int, filler char(200))", strict=True)
    batch = 200_000
    for start in range(0, rows, batch):
        if stopped():
            break
        session.execute(
            "INSERT INTO accounts SELECT g, (g::bigint * 7919) %% 100000, 'x' "
            "FROM generate_series(%s, %s) g", (start + 1, min(rows, start + batch)),
            strict=True)
    session.execute("ALTER TABLE accounts ADD PRIMARY KEY (id)", strict=True)
    session.execute("VACUUM ANALYZE accounts", strict=True)
    count = session.conn.execute("SELECT count(*) FROM accounts").fetchone()[0]
    if count != rows:
        raise SystemExit(f"setup failed: {count} rows in accounts, expected {rows}")
    size = session.conn.execute(
        "SELECT pg_total_relation_size('accounts') / 1048576").fetchone()[0]
    log(f"table accounts: {rows} rows ({size} MiB on disk)")
    return rows


def server_stats(session_lock: threading.Lock, info: Session) -> dict:
    with session_lock:
        try:
            if info.conn is None or info.conn.closed:
                info._connect()
            row = info.conn.execute(
                "SELECT count(*) FILTER (WHERE backend_type = 'client backend'), "
                "count(*) FROM pg_stat_activity").fetchone()
            return {"client_backends": row[0], "backends": row[1]}
        except psycopg.Error:
            info.conn = None
            return {"client_backends": None}


def ramp_workers(args, reporter: Reporter, start: float, make_worker) -> None:
    """Add one worker every --ramp-s up to --max-clients; restart after a crash."""
    workers: list[threading.Thread] = []
    halt = threading.Event()
    epoch = {"n": 0}

    def crashed() -> bool:
        return reporter.errors.get("connection", 0) > 0

    while run_until(args.duration_s, start):
        if len(workers) < args.max_clients:
            thread = threading.Thread(target=make_worker,
                                      args=(len(workers), halt, epoch["n"]), daemon=True)
            thread.start()
            workers.append(thread)
            reporter.phase = f"ramp{epoch['n']}:{len(workers)}"
        deadline = time.monotonic() + args.ramp_s
        while time.monotonic() < deadline and run_until(args.duration_s, start):
            time.sleep(0.25)
            if crashed() and workers:
                # Crash recovery: stop this ramp, let the server settle, restart.
                halt.set()
                for thread in workers:
                    thread.join(timeout=30)
                workers, halt = [], threading.Event()
                epoch["n"] += 1
                reporter.phase = f"recovery{epoch['n']}"
                time.sleep(args.recovery_wait_s)
                with reporter._lock:
                    reporter.errors.pop("connection", None)
                break
    halt.set()
    for thread in workers:
        thread.join(timeout=30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--duration-s", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--table-mib", type=float, default=64.0)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--tps", type=float, default=500.0)
    parser.add_argument("--scan-rows", type=int, default=20000)
    parser.add_argument("--max-clients", type=int, default=8)
    parser.add_argument("--ramp-s", type=float, default=15.0)
    parser.add_argument("--recovery-wait-s", type=float, default=10.0)
    parser.add_argument("--work-mem-mb", type=int, default=128)
    parser.add_argument("--sort-rows", type=int, default=1_500_000)
    parser.add_argument("--temp-buffers-mb", type=int, default=32)
    parser.add_argument("--mwm-start-mb", type=int, default=32)
    parser.add_argument("--mwm-step-mb", type=int, default=32)
    parser.add_argument("--mwm-max-mb", type=int, default=1024)
    parser.add_argument("--parallel-workers", type=int, default=2)
    args = parser.parse_args()

    install_signal_handlers()
    rng = random.Random(args.seed)
    info_lock = threading.Lock()
    reporter = Reporter()
    info = Session(reporter)
    reporter.extra_fn = lambda: server_stats(info_lock, info)
    reporter.start()
    start = time.monotonic()
    scenario = args.scenario.split("_")[0]
    log(f"scenario {args.scenario} seed={args.seed} duration={args.duration_s}s")

    setup = Session(reporter)
    reporter.phase = "setup"
    rows = create_table(setup, args.table_mib) if scenario in ("P1", "P2", "P5") else 0
    setup.close()
    reporter.phase = "load"

    if scenario in ("P1", "P2"):
        def client(index: int) -> None:
            local = random.Random(args.seed * 1000 + index)
            session = Session(reporter)
            pacer = Pacer(args.tps / args.clients)
            while run_until(args.duration_s, start):
                key = local.randrange(1, max(rows, 2))
                if scenario == "P1":
                    if local.random() < 0.5:
                        ok = session.execute("SELECT bal FROM accounts WHERE id = %s", (key,))
                    else:
                        ok = session.execute(
                            "UPDATE accounts SET bal = bal + 1 WHERE id = %s", (key,))
                    pacer.wait(1)
                else:
                    ok = session.execute(
                        "SELECT sum(bal) FROM accounts WHERE id BETWEEN %s AND %s",
                        (key, key + args.scan_rows))
                if not ok:
                    break
            session.close()

        threads = [threading.Thread(target=client, args=(i,), daemon=True)
                   for i in range(args.clients)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    elif scenario == "P3":
        def sorter(index: int, halt: threading.Event, epoch: int) -> None:
            session = Session(reporter, (f"SET work_mem = '{args.work_mem_mb}MB'",
                                         "SET max_parallel_workers_per_gather = 0"))
            while not halt.is_set() and run_until(args.duration_s, start):
                if not session.execute(
                        "SELECT g FROM (SELECT g, random() AS r FROM generate_series(1, %s) g) s "
                        "ORDER BY r OFFSET %s LIMIT 1", (args.sort_rows, args.sort_rows - 1)):
                    break
            session.close()
        ramp_workers(args, reporter, start, sorter)

    elif scenario == "P4":
        def holder(index: int, halt: threading.Event, epoch: int) -> None:
            session = Session(reporter, (f"SET temp_buffers = '{args.temp_buffers_mb}MB'",))
            fill_rows = int(args.temp_buffers_mb * 1024 * 1024 / ROW_BYTES * 0.95)
            if session.execute("CREATE TEMP TABLE IF NOT EXISTS t (id int, filler char(200))"):
                session.execute("INSERT INTO t SELECT g, 'x' FROM generate_series(1, %s) g",
                                (fill_rows,))
            generation = session.generation
            while not halt.is_set() and run_until(args.duration_s, start):
                if session.generation != generation:
                    break  # reconnected after a crash: temp table is gone
                if not session.execute("SELECT count(*) FROM t"):
                    break
                halt.wait(2.0)
            session.close()
        ramp_workers(args, reporter, start, holder)

    elif scenario == "P5":
        session = Session(reporter, (
            f"SET max_parallel_maintenance_workers = {args.parallel_workers}",))
        mwm = args.mwm_start_mb
        cycle = 0
        while run_until(args.duration_s, start):
            reporter.phase = f"index{cycle}:{mwm}MB"
            ok = (session.execute(f"SET maintenance_work_mem = '{mwm}MB'")
                  and session.execute("DROP INDEX IF EXISTS acc_idx")
                  and session.execute("CREATE INDEX acc_idx ON accounts (filler, bal, id)"))
            if not ok:
                break
            if reporter.errors.get("connection"):
                mwm = args.mwm_start_mb  # crash recovery: start the ramp again
                with reporter._lock:
                    reporter.errors.pop("connection", None)
            else:
                mwm = min(args.mwm_max_mb, mwm + args.mwm_step_mb)
            cycle += 1
            time.sleep(rng.uniform(1.0, 3.0))
        session.close()
    else:
        raise SystemExit(f"unknown scenario {args.scenario!r}")

    reporter.phase = "done"
    reporter.emit()
    log("load generator finished")


if __name__ == "__main__":
    main()
