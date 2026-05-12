"""CSV result writer with the spec'd schema and a resume helper."""

from __future__ import annotations

import csv
import logging
import os
import threading
from dataclasses import dataclass, asdict
from typing import Iterable, Iterator, Optional, Set, Tuple

log = logging.getLogger(__name__)

CSV_FIELDS = [
    "run_id",
    "timestamp",
    "engine",
    "model",
    "prompt_tokens",
    "output_tokens",
    "concurrency",
    "repeat",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "decode_tps",
    "throughput_tps",
    "peak_rss_gb",
    "model_load_seconds",
    "errors",
    "notes",
]


@dataclass
class ResultRow:
    run_id: str
    timestamp: str
    engine: str
    model: str
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    repeat: int
    ttft_p50_ms: Optional[float]
    ttft_p95_ms: Optional[float]
    itl_p50_ms: Optional[float]
    itl_p95_ms: Optional[float]
    decode_tps: Optional[float]
    throughput_tps: Optional[float]
    peak_rss_gb: Optional[float]
    model_load_seconds: Optional[float]
    errors: int
    notes: str = ""


class CSVResults:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    def append(self, row: ResultRow) -> None:
        d = asdict(row)
        with self._lock, open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writerow({k: ("" if v is None else v) for k, v in d.items()})

    def completed_cells(self) -> Set[Tuple[str, str, int, int, int]]:
        """Return (engine, model, prompt_tokens, concurrency, repeat) tuples already in CSV."""
        out: Set[Tuple[str, str, int, int, int]] = set()
        if not os.path.exists(self.path):
            return out
        with open(self.path, "r", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    out.add((
                        row["engine"],
                        row["model"],
                        int(row["prompt_tokens"]),
                        int(row["concurrency"]),
                        int(row["repeat"]),
                    ))
                except (KeyError, ValueError):
                    continue
        return out

    def iter_rows(self) -> Iterator[dict]:
        if not os.path.exists(self.path):
            return iter(())
        with open(self.path, "r", newline="") as f:
            yield from csv.DictReader(f)
