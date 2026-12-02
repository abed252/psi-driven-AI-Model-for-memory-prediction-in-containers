"""Shared load-generator plumbing: rate pacing, 1 Hz reporting, shutdown.

Every generator prints one JSON record per second on stdout:
  {"type": "loadgen", "mono", "wall", "phase", "ops", "bytes", "errors": {...},
   "p50_ms", "p99_ms", ...extra}
and human-readable logs on stderr. These records are run outcomes (client
throughput, latency, errors) and are never used as model features.
"""

from __future__ import annotations

import json
import signal
import sys
import threading
import time

_stop = threading.Event()


def install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, lambda *_: _stop.set())
    signal.signal(signal.SIGINT, lambda *_: _stop.set())


def stopped() -> bool:
    return _stop.is_set()


def log(message: str) -> None:
    sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")
    sys.stderr.flush()


class Reporter:
    """Thread-safe per-second counters, emitted by a background thread."""

    def __init__(self, extra_fn=None):
        self._lock = threading.Lock()
        self._reset()
        self.phase = "init"
        self.extra_fn = extra_fn
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _reset(self) -> None:
        self.ops = 0
        self.bytes = 0
        self.errors: dict[str, int] = {}
        self.latencies: list[float] = []

    def start(self) -> None:
        self._thread.start()

    def record(self, n_ops: int, latency_s: float, nbytes: int = 0) -> None:
        with self._lock:
            self.ops += n_ops
            self.bytes += nbytes
            self.latencies.append(latency_s * 1000.0)

    def error(self, kind: str) -> None:
        with self._lock:
            self.errors[kind] = self.errors.get(kind, 0) + 1

    def _loop(self) -> None:
        deadline = time.monotonic()
        while not _stop.is_set():
            deadline += 1.0
            _stop.wait(max(0.0, deadline - time.monotonic()))
            self.emit()

    def emit(self) -> None:
        with self._lock:
            lat = sorted(self.latencies)
            record = {
                "type": "loadgen", "mono": time.monotonic(), "wall": time.time(),
                "phase": self.phase, "ops": self.ops, "bytes": self.bytes,
                "errors": dict(self.errors),
                "p50_ms": lat[len(lat) // 2] if lat else None,
                "p99_ms": lat[min(len(lat) - 1, int(len(lat) * 0.99))] if lat else None,
            }
            self._reset()
        if self.extra_fn is not None:
            try:
                record.update(self.extra_fn())
            except Exception as err:  # the app may be down; report, don't crash
                record["extra_error"] = type(err).__name__
        sys.stdout.write(json.dumps(record) + "\n")
        sys.stdout.flush()


class Pacer:
    """Keep a long-run average rate (units per second) without bursting."""

    def __init__(self, rate_per_s: float):
        self.rate = rate_per_s
        self.start = time.monotonic()
        self.done = 0.0

    def wait(self, units: float) -> None:
        self.done += units
        if self.rate <= 0:
            return
        target = self.start + self.done / self.rate
        delay = target - time.monotonic()
        if delay > 0:
            _stop.wait(delay)


def run_until(duration_s: float, start: float) -> bool:
    return not _stop.is_set() and time.monotonic() - start < duration_s
