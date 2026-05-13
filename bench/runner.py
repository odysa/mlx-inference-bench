"""Benchmark orchestration. Walks engines × matrix × repeats with idle gaps."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .client import OAIClient
from .engines import EngineSpec, ServerHandle, ServerStartupError, render_cmd
from .memory import RSSSampler
from .results import CSVResults, ResultRow
from .workload import PromptBuilder, token_count_estimator
from . import guidellm_runner

log = logging.getLogger(__name__)


@dataclass
class MatrixSpec:
    prompt_tokens: List[int]
    output_tokens: int
    concurrency: List[int]
    temperature: float = 0.0


@dataclass
class RunConfig:
    output_dir: str
    host: str
    port: int
    warmup_requests: int
    repeats: int
    inter_cell_idle_seconds: int
    inter_engine_idle_seconds: int
    request_timeout_seconds: float
    server_ready_timeout_seconds: float
    seed: int = 42
    only_engines: Optional[Sequence[str]] = None
    resume: bool = False
    dry_run: bool = False
    skip_thermal_idle: bool = False
    load_gen: str = "builtin"  # "builtin" (our async client) | "guidellm"
    guidellm_bin: Optional[str] = None  # path to the guidellm binary
    guidellm_request_format: str = "/v1/completions"


def _model_substitutions(model_cfg: Dict[str, str], port: int) -> Dict[str, str]:
    subs = dict(model_cfg)
    subs["port"] = str(port)
    return subs


def _served_model_name(spec: EngineSpec, model_cfg: Dict[str, str]) -> str:
    """Pick the model name to send in the OpenAI request body, per engine type."""
    overrides = model_cfg.get("served_name_overrides") or {}
    if spec.name in overrides:
        return overrides[spec.name]
    if spec.type == "ollama":
        return model_cfg.get("ollama_tag") or model_cfg["mlx"]
    if spec.type == "gguf":
        return os.path.basename(model_cfg.get("gguf", "model"))
    return model_cfg["mlx"]


class BenchRunner:
    def __init__(
        self,
        engines: List[EngineSpec],
        model_name: str,
        model_cfg: Dict[str, str],
        matrix: MatrixSpec,
        run_cfg: RunConfig,
        results: CSVResults,
    ):
        self.engines = engines
        self.model_name = model_name
        self.model_cfg = model_cfg
        self.matrix = matrix
        self.cfg = run_cfg
        self.results = results

        if run_cfg.only_engines:
            wanted = set(run_cfg.only_engines)
            self.engines = [e for e in engines if e.name in wanted]

        self.prompt_builder = PromptBuilder(model_cfg["tokenizer"], seed=run_cfg.seed)
        self.token_counter = token_count_estimator(model_cfg.get("tokenizer"))
        self._done = self.results.completed_cells() if run_cfg.resume else set()

    def _should_skip(self, engine: str, prompt_tokens: int, concurrency: int, repeat: int) -> bool:
        if not self.cfg.resume:
            return False
        return (engine, self.model_name, prompt_tokens, concurrency, repeat) in self._done

    def _planned_cells(self, engine_name: str) -> List[tuple[int, int, int]]:
        cells = []
        for pt in self.matrix.prompt_tokens:
            for c in self.matrix.concurrency:
                for r in range(self.cfg.repeats):
                    if self._should_skip(engine_name, pt, c, r):
                        continue
                    cells.append((pt, c, r))
        return cells

    def describe_plan(self) -> str:
        lines = ["DRY RUN PLAN", "=" * 40]
        total = 0
        for spec in self.engines:
            cells = self._planned_cells(spec.name)
            total += len(cells)
            lines.append(f"\nEngine: {spec.name} ({spec.type})")
            cmd = render_cmd(spec.cmd, _model_substitutions(self.model_cfg, self.cfg.port))
            lines.append(f"  cmd: {' '.join(cmd)}")
            lines.append(f"  served-as: {_served_model_name(spec, self.model_cfg)}")
            lines.append(f"  cells to run: {len(cells)}")
            for pt, c, r in cells[:6]:
                lines.append(f"    prompt={pt} concurrency={c} repeat={r}")
            if len(cells) > 6:
                lines.append(f"    ... and {len(cells) - 6} more")
        lines.append(f"\nTOTAL cells: {total}")
        return "\n".join(lines)

    def run(self) -> None:
        if self.cfg.dry_run:
            print(self.describe_plan())
            return

        for i, spec in enumerate(self.engines):
            self._run_engine(spec)
            if i < len(self.engines) - 1 and not self.cfg.skip_thermal_idle:
                idle = self.cfg.inter_engine_idle_seconds
                log.info("inter-engine idle: %ds (thermal cool-down)", idle)
                time.sleep(idle)

    def _run_engine(self, spec: EngineSpec) -> None:
        cells = self._planned_cells(spec.name)
        if not cells:
            log.info("[%s] all cells already in CSV; skipping", spec.name)
            return

        cmd = render_cmd(spec.cmd, _model_substitutions(self.model_cfg, self.cfg.port))
        env = {k: v.replace("{port}", str(self.cfg.port)) for k, v in spec.env.items()}
        env = {k: v.format(**self.model_cfg) if "{" in v else v for k, v in env.items()}

        engine_spec = EngineSpec(
            name=spec.name,
            type=spec.type,
            cmd=cmd,
            ready_endpoint=spec.ready_endpoint,
            env=env,
            pull_first=spec.pull_first.format(**self.model_cfg) if spec.pull_first else None,
        )

        log_dir = os.path.join(self.cfg.output_dir, "logs")
        server = ServerHandle(
            engine_spec,
            host=self.cfg.host,
            port=self.cfg.port,
            ready_timeout=self.cfg.server_ready_timeout_seconds,
            log_dir=log_dir,
        )

        try:
            server.start()
        except ServerStartupError as e:
            log.error("[%s] startup failed: %s — skipping engine", spec.name, e)
            self._record_failed_engine(spec.name, str(e))
            return

        sampler = RSSSampler(server.pid, interval_seconds=1.0)
        sampler.start()

        try:
            self._warmup(server, spec)
            for pt, c, r in cells:
                self._run_cell(server, sampler, spec, pt, c, r)
                if not self.cfg.skip_thermal_idle:
                    time.sleep(self.cfg.inter_cell_idle_seconds)
        finally:
            sampler.stop()
            server.stop()

    def _warmup(self, server: ServerHandle, spec) -> None:
        if self.cfg.warmup_requests <= 0:
            return
        prompt = "Hello, please introduce yourself briefly."
        served_name = _served_model_name(spec, self.model_cfg)
        client = OAIClient(server.base_url, served_name, self.cfg.request_timeout_seconds, self.token_counter)
        log.info("[%s] warmup: %d requests", spec.name, self.cfg.warmup_requests)
        asyncio.run(client.warmup(self.cfg.warmup_requests, prompt))

    def _run_cell(
        self,
        server: ServerHandle,
        sampler: RSSSampler,
        spec,
        prompt_tokens: int,
        concurrency: int,
        repeat: int,
    ) -> None:
        served_name = _served_model_name(spec, self.model_cfg)
        notes_parts: List[str] = []
        if prompt_tokens >= 8192:
            notes_parts.append("long-prompt; prompts distinct to defeat prefix caching")

        log.info("[%s] cell prompt=%d concurrency=%d repeat=%d", spec.name, prompt_tokens, concurrency, repeat)

        sampler.reset()
        try:
            if self.cfg.load_gen == "guidellm":
                if not self.cfg.guidellm_bin:
                    raise RuntimeError("--load-gen=guidellm requires guidellm_bin to be set")
                cell = guidellm_runner.run_cell(
                    guidellm_bin=self.cfg.guidellm_bin,
                    target_url=server.base_url,
                    model=served_name,
                    processor=self.model_cfg["tokenizer"],
                    prompt_tokens=prompt_tokens,
                    output_tokens=self.matrix.output_tokens,
                    concurrency=concurrency,
                    request_format=self.cfg.guidellm_request_format,
                    timeout_seconds=self.cfg.request_timeout_seconds,
                )
                notes_parts.append("load-gen=guidellm")
            else:
                prompt_set = self.prompt_builder.build(
                    prompt_tokens=prompt_tokens,
                    count=concurrency,
                    cell_tag=f"{spec.name}-{prompt_tokens}-{concurrency}-{repeat}",
                )
                client = OAIClient(
                    server.base_url, served_name, self.cfg.request_timeout_seconds, self.token_counter
                )
                cell = asyncio.run(
                    client.run_cell(
                        prompts=prompt_set.prompts,
                        max_tokens=self.matrix.output_tokens,
                        temperature=self.matrix.temperature,
                    )
                )
        except Exception as e:
            log.exception("[%s] cell crashed: %s", spec.name, e)
            self._record_failed_cell(spec.name, prompt_tokens, concurrency, repeat, str(e))
            return

        peak_rss_gb = sampler.peak_rss_bytes() / (1024**3) if sampler.samples else None

        ttft_p50, ttft_p95 = cell.ttft_percentiles()
        itl_p50, itl_p95 = cell.itl_percentiles()
        avg_output = cell.output_tokens_avg()

        row = ResultRow(
            run_id=str(uuid.uuid4()),
            timestamp=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            engine=spec.name,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            output_tokens=avg_output,
            concurrency=concurrency,
            repeat=repeat,
            ttft_p50_ms=ttft_p50,
            ttft_p95_ms=ttft_p95,
            itl_p50_ms=itl_p50,
            itl_p95_ms=itl_p95,
            decode_tps=cell.decode_tps_median(),
            throughput_tps=cell.throughput_tps(),
            peak_rss_gb=peak_rss_gb,
            model_load_seconds=server.model_load_seconds,
            errors=cell.errors,
            notes="; ".join(notes_parts),
        )
        self.results.append(row)

    def _record_failed_engine(self, engine: str, msg: str) -> None:
        row = ResultRow(
            run_id=str(uuid.uuid4()),
            timestamp=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            engine=engine,
            model=self.model_name,
            prompt_tokens=0,
            output_tokens=0,
            concurrency=0,
            repeat=0,
            ttft_p50_ms=None,
            ttft_p95_ms=None,
            itl_p50_ms=None,
            itl_p95_ms=None,
            decode_tps=None,
            throughput_tps=None,
            peak_rss_gb=None,
            model_load_seconds=None,
            errors=1,
            notes=f"engine startup failed: {msg[:300]}",
        )
        self.results.append(row)

    def _record_failed_cell(
        self,
        engine: str,
        prompt_tokens: int,
        concurrency: int,
        repeat: int,
        msg: str,
    ) -> None:
        row = ResultRow(
            run_id=str(uuid.uuid4()),
            timestamp=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            engine=engine,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            output_tokens=0,
            concurrency=concurrency,
            repeat=repeat,
            ttft_p50_ms=None,
            ttft_p95_ms=None,
            itl_p50_ms=None,
            itl_p95_ms=None,
            decode_tps=None,
            throughput_tps=None,
            peak_rss_gb=None,
            model_load_seconds=None,
            errors=1,
            notes=f"cell crashed: {msg[:300]}",
        )
        self.results.append(row)
