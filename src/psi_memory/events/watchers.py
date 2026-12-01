"""Independent OOM evidence channels that run alongside a workload.

- DockerEventsWatcher: `docker events` for the target container (oom, die,
  kill), each line stamped with the receiving process's monotonic clock.
- KmsgWatcher: a privileged sidecar running workloads/kmsg_watch.py, which
  streams OOM-related kernel messages.

Both write JSON lines to their own file; attribution.py merges them with the
sampler's memory.events records afterwards. Watchers are started before the
workload container so no event can be missed.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from pathlib import Path

from psi_memory.environment.docker_cli import run_docker

log = logging.getLogger(__name__)


class LineWatcher:
    """Run a command and persist each JSON stdout line (stamped) to a file."""

    def __init__(self, cmd: list[str], out_path: Path, ready_type: str | None = None):
        self.cmd = cmd
        self.out_path = out_path
        self.ready_type = ready_type
        self._ready = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self.lines = 0

    def start(self, ready_timeout_s: float = 30.0) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True,
                                      encoding="utf-8")
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        if self.ready_type is None:
            self._ready.set()
        elif not self._ready.wait(ready_timeout_s):
            log.warning("watcher %s not ready after %.0fs", self.cmd[:4], ready_timeout_s)

    def _pump(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        with open(self.out_path, "w", encoding="utf-8") as sink:
            for line in self._proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                record.setdefault("recv_mono", time.monotonic())
                record.setdefault("recv_wall", time.time())
                if self.ready_type and record.get("type") == self.ready_type:
                    self._ready.set()
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                self.lines += 1

    def stop(self, drain_s: float = 2.0) -> None:
        time.sleep(drain_s)  # late events (e.g. docker 'die') still arrive
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=10)


class DockerEventsWatcher(LineWatcher):
    def __init__(self, container_name: str, out_path: Path):
        super().__init__(
            ["docker", "events", "--filter", f"container={container_name}",
             "--filter", "event=oom", "--filter", "event=die",
             "--filter", "event=kill", "--format", "{{json .}}"],
            out_path,
        )


class KmsgWatcher(LineWatcher):
    def __init__(self, out_path: Path, image: str, sidecar_name: str):
        self.sidecar_name = sidecar_name
        super().__init__(
            ["docker", "run", "--rm", "--name", sidecar_name, "--privileged",
             image, "python", "/app/kmsg_watch.py"],
            out_path, ready_type="kmsg_header",
        )

    def stop(self, drain_s: float = 2.0) -> None:
        time.sleep(drain_s)
        run_docker("rm", "-f", self.sidecar_name, check=False)
        super().stop(drain_s=0.0)
