"""Kernel-log watcher: stream OOM-related kernel messages as JSON lines.

Runs in a privileged helper container (needs /dev/kmsg). Starts at the end
of the kernel ring buffer, so only messages emitted after startup are
reported. Each line carries the kernel timestamp and this process's
monotonic clock at read time (same kernel, so it is comparable with the
sampler's "mono").

  {"type": "kmsg", "mono": ..., "wall": ..., "kernel_ts": ..., "msg": "..."}
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import time

OOM_PATTERN = re.compile(r"oom-kill:|Killed process|invoked oom-killer|"
                         r"out of memory", re.IGNORECASE)


def parse_kmsg_line(raw: str) -> tuple[float, str] | None:
    """'<prio>,<seq>,<usec>,<flags>;<message>' -> (seconds, message)."""
    header, sep, message = raw.partition(";")
    if not sep:
        return None
    fields = header.split(",")
    if len(fields) < 3:
        return None
    try:
        return int(fields[2]) / 1e6, message.rstrip("\n")
    except ValueError:
        return None


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    fd = os.open("/dev/kmsg", os.O_RDONLY)
    os.lseek(fd, 0, os.SEEK_END)
    sys.stdout.write(json.dumps({"type": "kmsg_header", "mono": time.monotonic(),
                                 "wall": time.time()}) + "\n")
    sys.stdout.flush()
    while True:
        try:
            raw = os.read(fd, 8192).decode("utf-8", errors="replace")
        except BrokenPipeError:
            return
        except OSError:
            continue  # EPIPE: ring buffer overrun; next read resumes
        parsed = parse_kmsg_line(raw)
        if parsed is None or not OOM_PATTERN.search(parsed[1]):
            continue
        sys.stdout.write(json.dumps({
            "type": "kmsg", "mono": time.monotonic(), "wall": time.time(),
            "kernel_ts": parsed[0], "msg": parsed[1],
        }) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
