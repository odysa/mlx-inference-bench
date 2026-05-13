"""Run one benchmark cell via the `guidellm` CLI and parse its JSON report.

Why this exists: guidellm has well-tested load patterns and percentile math.
We wrap it so it slots into our engine-lifecycle harness (engines.py / memory.py
/ runner.py do the work guidellm does NOT do).

macOS-specific env vars are set on every invocation — see the
`guidellm-on-macos` project memory for the why.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Optional, Sequence

log = logging.getLogger(__name__)

# --- macOS fork-safety env vars. Required to avoid SIGSEGV in _scproxy. ---
MACOS_SAFE_ENV = {
    "NO_PROXY": "*",
    "no_proxy": "*",
    "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES",
}


@dataclass
class CellSummary:
    """Quack-alike for client.CellResult — same method shape runner.py reads."""

    _ttft_p50_ms: Optional[float]
    _ttft_p95_ms: Optional[float]
    _itl_p50_ms: Optional[float]
    _itl_p95_ms: Optional[float]
    _decode_tps_p50: Optional[float]
    _throughput_tps: Optional[float]
    _output_tokens_avg: int
    errors: int
    cell_duration_seconds: float

    # Match client.CellResult's method interface so runner.py needs no branching.
    def ttft_percentiles(self):
        return self._ttft_p50_ms, self._ttft_p95_ms

    def itl_percentiles(self):
        return self._itl_p50_ms, self._itl_p95_ms

    def decode_tps_median(self) -> Optional[float]:
        return self._decode_tps_p50

    def throughput_tps(self) -> Optional[float]:
        return self._throughput_tps

    def output_tokens_avg(self) -> int:
        return self._output_tokens_avg


def _get(d: dict, *path, default=None):
    """Safe nested dict access."""
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _parse_benchmark(b: dict) -> CellSummary:
    """Extract our metrics from one guidellm benchmark record."""
    m = b.get("metrics", {})

    def pct(metric_name: str, pct_key: str) -> Optional[float]:
        v = _get(m, metric_name, "successful", "percentiles", pct_key)
        return float(v) if v is not None else None

    def med(metric_name: str) -> Optional[float]:
        v = _get(m, metric_name, "successful", "median")
        return float(v) if v is not None else None

    def mean(metric_name: str) -> Optional[float]:
        v = _get(m, metric_name, "successful", "mean")
        return float(v) if v is not None else None

    ttft_p50 = pct("time_to_first_token_ms", "p50")
    ttft_p95 = pct("time_to_first_token_ms", "p95")
    itl_p50 = pct("inter_token_latency_ms", "p50")
    itl_p95 = pct("inter_token_latency_ms", "p95")

    # Per-request decode rate = 1 / TPOT. guidellm reports TPOT in ms.
    tpot_median_ms = med("time_per_output_token_ms")
    decode_tps_p50 = (1000.0 / tpot_median_ms) if tpot_median_ms and tpot_median_ms > 0 else None

    throughput_tps = mean("output_tokens_per_second")
    output_tokens_avg_f = mean("output_token_count") or 0.0

    errors = int(_get(b, "scheduler_state", "errored_requests", default=0) or 0)
    duration = float(_get(b, "duration", default=0.0) or 0.0)

    return CellSummary(
        _ttft_p50_ms=ttft_p50,
        _ttft_p95_ms=ttft_p95,
        _itl_p50_ms=itl_p50,
        _itl_p95_ms=itl_p95,
        _decode_tps_p50=decode_tps_p50,
        _throughput_tps=throughput_tps,
        _output_tokens_avg=int(round(output_tokens_avg_f)),
        errors=errors,
        cell_duration_seconds=duration,
    )


def run_cell(
    *,
    guidellm_bin: str,
    target_url: str,
    model: str,
    processor: str,
    prompt_tokens: int,
    output_tokens: int,
    concurrency: int,
    max_requests: Optional[int] = None,
    max_seconds: float = 180.0,
    request_format: str = "/v1/completions",
    extra_env: Optional[dict] = None,
    timeout_seconds: float = 600.0,
) -> CellSummary:
    """Run guidellm for one cell and return a CellSummary.

    Defaults to /v1/completions because chat-completions plus reasoning models
    yields zero captured tokens (Qwen3 emits via delta.reasoning, which guidellm
    doesn't watch). Override request_format for non-reasoning models if desired.
    """
    if max_requests is None:
        # Run enough requests so percentiles mean something, but cap.
        max_requests = max(concurrency * 3, 8)

    with tempfile.TemporaryDirectory(prefix="guidellm_") as outdir:
        cmd = [
            guidellm_bin,
            "benchmark", "run",
            "--target", target_url,
            "--model", model,
            "--processor", processor,
            "--request-format", request_format,
            "--rate-type", "concurrent",
            "--rate", str(concurrency),
            "--max-requests", str(max_requests),
            "--max-seconds", str(int(max_seconds)),
            "--data", f"prompt_tokens={prompt_tokens},output_tokens={output_tokens}",
            "--output-dir", outdir,
            "--outputs", "json",
            "--disable-progress",
        ]

        env = os.environ.copy()
        env.update(MACOS_SAFE_ENV)
        if extra_env:
            env.update(extra_env)

        log.info("guidellm: prompt=%d output=%d concurrency=%d max_requests=%d",
                 prompt_tokens, output_tokens, concurrency, max_requests)
        t0 = time.time()
        r = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout_seconds)
        if r.returncode != 0:
            tail = (r.stdout + r.stderr).decode(errors="replace")[-1000:]
            raise RuntimeError(f"guidellm exited {r.returncode}: {tail}")
        log.info("guidellm finished in %.1fs", time.time() - t0)

        # Default output filename is benchmarks.json.
        json_path = os.path.join(outdir, "benchmarks.json")
        if not os.path.exists(json_path):
            # Some versions write benchmark.json
            for alt in ("benchmark.json",):
                p = os.path.join(outdir, alt)
                if os.path.exists(p):
                    json_path = p
                    break
            else:
                raise RuntimeError(f"guidellm did not produce JSON; outputs: {os.listdir(outdir)}")

        with open(json_path, "r") as f:
            doc = json.load(f)

        benchmarks = doc.get("benchmarks") or []
        if not benchmarks:
            raise RuntimeError("guidellm JSON has no benchmarks array")

        return _parse_benchmark(benchmarks[0])
