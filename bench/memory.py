"""Background RSS sampler. Tracks a server process and all its children.

Ollama in particular forks a runner subprocess that holds the model weights, so
summing children is required to get an accurate footprint.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import psutil

log = logging.getLogger(__name__)


@dataclass
class MemorySample:
    t: float
    rss_bytes: int


class RSSSampler:
    """Sample process+children RSS at a fixed interval in a background thread."""

    def __init__(self, pid: int, interval_seconds: float = 1.0):
        self.pid = pid
        self.interval = interval_seconds
        self.samples: List[MemorySample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self.samples.clear()
        self._thread = threading.Thread(target=self._run, name=f"rss-{self.pid}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval * 3)
            self._thread = None

    def reset(self) -> None:
        """Clear samples without stopping the thread — call between cells."""
        self.samples.clear()

    def peak_rss_bytes(self) -> int:
        return max((s.rss_bytes for s in self.samples), default=0)

    def _run(self) -> None:
        try:
            root = psutil.Process(self.pid)
        except psutil.NoSuchProcess:
            log.warning("RSSSampler: pid %d already gone", self.pid)
            return

        while not self._stop.is_set():
            t = time.time()
            try:
                total = root.memory_info().rss
                for child in root.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                self.samples.append(MemorySample(t=t, rss_bytes=total))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            self._stop.wait(self.interval)
