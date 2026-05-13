"""Async OpenAI-compatible client with streaming. Records per-request timings.

Concurrency model: all N requests in a cell are launched within a 100ms window
to approximate a burst arrival. TTFT is measured from request-send to first
data byte of the first content delta. Inter-token latency is the mean gap
between successive content chunks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import httpx

log = logging.getLogger(__name__)


@dataclass
class RequestResult:
    start_time: float
    first_token_time: Optional[float]
    end_time: Optional[float]
    output_tokens: int
    output_text: str = ""
    error: Optional[str] = None
    # Per-chunk wall times for ITL.
    chunk_times: List[float] = field(default_factory=list)

    @property
    def ttft_ms(self) -> Optional[float]:
        if self.first_token_time is None:
            return None
        return (self.first_token_time - self.start_time) * 1000.0

    @property
    def total_seconds(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return self.end_time - self.start_time

    @property
    def decode_seconds(self) -> Optional[float]:
        if self.first_token_time is None or self.end_time is None:
            return None
        return self.end_time - self.first_token_time

    @property
    def decode_tps(self) -> Optional[float]:
        d = self.decode_seconds
        if d is None or d <= 0 or self.output_tokens <= 1:
            return None
        # output_tokens includes the first token; spread tokens-after-first across decode time.
        return (self.output_tokens - 1) / d

    def itl_samples_ms(self) -> List[float]:
        """ITL = gap between successive streamed content chunks."""
        if len(self.chunk_times) < 2:
            return []
        gaps = []
        for a, b in zip(self.chunk_times, self.chunk_times[1:]):
            gaps.append((b - a) * 1000.0)
        return gaps


@dataclass
class CellResult:
    requests: List[RequestResult]
    cell_start: float
    cell_end: float

    @property
    def successful(self) -> List[RequestResult]:
        return [r for r in self.requests if r.error is None and r.end_time is not None]

    @property
    def errors(self) -> int:
        return sum(1 for r in self.requests if r.error is not None)

    def ttft_percentiles(self) -> tuple[Optional[float], Optional[float]]:
        vals = [r.ttft_ms for r in self.successful if r.ttft_ms is not None]
        if not vals:
            return None, None
        return _percentile(vals, 50), _percentile(vals, 95)

    def itl_percentiles(self) -> tuple[Optional[float], Optional[float]]:
        all_gaps: List[float] = []
        for r in self.successful:
            all_gaps.extend(r.itl_samples_ms())
        if not all_gaps:
            return None, None
        return _percentile(all_gaps, 50), _percentile(all_gaps, 95)

    def decode_tps_median(self) -> Optional[float]:
        vals = [r.decode_tps for r in self.successful if r.decode_tps is not None]
        if not vals:
            return None
        return statistics.median(vals)

    def throughput_tps(self) -> Optional[float]:
        toks = sum(r.output_tokens for r in self.successful)
        duration = self.cell_end - self.cell_start
        if duration <= 0 or toks == 0:
            return None
        return toks / duration

    def output_tokens_avg(self) -> int:
        succ = self.successful
        if not succ:
            return 0
        return sum(r.output_tokens for r in succ) // len(succ)


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


class OAIClient:
    """Issues streaming OpenAI chat completions concurrently."""

    def __init__(
        self,
        base_url: str,
        model: str,
        request_timeout: float = 600.0,
        token_counter: Optional[Callable[[str], int]] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.request_timeout = request_timeout
        self.token_counter = token_counter

    async def _one_request(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> RequestResult:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        result = RequestResult(
            start_time=time.time(),
            first_token_time=None,
            end_time=None,
            output_tokens=0,
        )
        usage_tokens: Optional[int] = None
        try:
            async with client.stream(
                "POST",
                self.base_url + "/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=self.request_timeout,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    result.error = f"HTTP {resp.status_code}: {body[:400]}"
                    result.end_time = time.time()
                    return result

                async for raw in resp.aiter_lines():
                    if not raw:
                        continue
                    if raw.startswith("data: "):
                        raw = raw[6:]
                    raw = raw.strip()
                    if raw == "[DONE]" or not raw:
                        continue
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    if "usage" in chunk and chunk["usage"]:
                        u = chunk["usage"]
                        if isinstance(u, dict) and u.get("completion_tokens") is not None:
                            usage_tokens = int(u["completion_tokens"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    # Qwen3 and other reasoning models stream thinking tokens in
                    # `reasoning` (or `reasoning_content`) before the final `content`.
                    # All of these are generated tokens for the purposes of TTFT/ITL/throughput.
                    piece = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")
                    if piece:
                        now = time.time()
                        if result.first_token_time is None:
                            result.first_token_time = now
                        result.chunk_times.append(now)
                        result.output_text += piece
            result.end_time = time.time()
        except Exception as e:
            result.error = f"{type(e).__name__}: {e}"
            result.end_time = time.time()
            return result

        if usage_tokens is not None:
            result.output_tokens = usage_tokens
        elif self.token_counter is not None and result.output_text:
            result.output_tokens = self.token_counter(result.output_text)
        else:
            # Heuristic: count chunks (each chunk ≈ 1 token for most OpenAI-compat servers).
            result.output_tokens = len(result.chunk_times)

        return result

    async def run_cell(
        self,
        prompts: Sequence[str],
        max_tokens: int,
        temperature: float,
        launch_window_seconds: float = 0.1,
    ) -> CellResult:
        """Run len(prompts) requests concurrently. Returns a CellResult."""
        # http2 helps with concurrent streams on a single conn; some servers don't support it.
        limits = httpx.Limits(max_keepalive_connections=max(8, len(prompts) * 2),
                              max_connections=max(8, len(prompts) * 4))
        async with httpx.AsyncClient(limits=limits, timeout=self.request_timeout) as client:
            cell_start = time.time()

            async def staged(i: int, prompt: str) -> RequestResult:
                if len(prompts) > 1:
                    await asyncio.sleep(launch_window_seconds * (i / max(1, len(prompts) - 1)))
                return await self._one_request(client, prompt, max_tokens, temperature)

            results = await asyncio.gather(*[staged(i, p) for i, p in enumerate(prompts)])
            cell_end = time.time()

        return CellResult(requests=list(results), cell_start=cell_start, cell_end=cell_end)

    async def warmup(self, count: int, prompt: str, max_tokens: int = 32, temperature: float = 0.0) -> None:
        async with httpx.AsyncClient(timeout=self.request_timeout) as client:
            for i in range(count):
                try:
                    await self._one_request(client, prompt, max_tokens, temperature)
                except Exception as e:
                    log.warning("warmup #%d failed: %s", i, e)
