#!/usr/bin/env python3
"""MLX inference engine benchmark — entrypoint.

Usage:
    python bench.py --config config.yaml
    python bench.py --config config.yaml --only mlx-lm
    python bench.py --config config.yaml --dry-run
    python bench.py --config config.yaml --resume
    python bench.py --plot-only --csv results/results.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict

import yaml

from bench.engines import EngineSpec
from bench.plot import render_all
from bench.results import CSVResults
from bench.runner import BenchRunner, MatrixSpec, RunConfig


def _parse_engines(raw: list) -> list[EngineSpec]:
    out = []
    for item in raw:
        out.append(EngineSpec(
            name=item["name"],
            type=item["type"],
            cmd=list(item["cmd"]),
            ready_endpoint=item.get("ready_endpoint", "/v1/models"),
            env=dict(item.get("env") or {}),
            pull_first=item.get("pull_first"),
            workdir=item.get("workdir"),
        ))
    return out


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    p = argparse.ArgumentParser(description="MLX engine benchmark harness")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--dry-run", action="store_true", help="print plan, don't launch servers")
    p.add_argument("--only", action="append", default=None, help="restrict to an engine name (repeatable)")
    p.add_argument("--resume", action="store_true", help="skip cells already in results CSV")
    p.add_argument("--skip-plots", action="store_true")
    p.add_argument("--plot-only", action="store_true", help="render plots from existing CSV; no benchmarking")
    p.add_argument("--csv", default=None, help="override CSV path")
    p.add_argument("--no-thermal-idle", action="store_true", help="disable inter-cell/engine cool-downs (faster, hotter)")
    p.add_argument("--load-gen", choices=["builtin", "guidellm"], default="builtin",
                   help="load generator: 'builtin' uses our async httpx client; 'guidellm' shells out to the guidellm CLI")
    p.add_argument("--guidellm-bin", default=None,
                   help="path to the guidellm CLI (required when --load-gen=guidellm). Tip: use a Python 3.12/3.13 venv.")
    p.add_argument("--guidellm-request-format", default="/v1/completions",
                   help="request endpoint guidellm hits. Default /v1/completions bypasses chat templates so reasoning models stream visible tokens.")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    _setup_logging(args.log_level)

    cfg = _load_config(args.config)
    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    csv_path = args.csv or os.path.join(output_dir, "results.csv")
    results = CSVResults(csv_path)

    if args.plot_only:
        plots_dir = os.path.join(output_dir, "plots")
        written = render_all(csv_path, plots_dir)
        for p_ in written:
            print(p_)
        return 0

    active_model_key = cfg["active_model"]
    model_cfg = cfg["models"][active_model_key]

    engines = _parse_engines(cfg["engines"])

    matrix = MatrixSpec(
        prompt_tokens=list(cfg["matrix"]["prompt_tokens"]),
        output_tokens=int(cfg["matrix"]["output_tokens"]),
        concurrency=list(cfg["matrix"]["concurrency"]),
        temperature=float(cfg["matrix"].get("temperature", 0.0)),
    )

    run_cfg = RunConfig(
        output_dir=output_dir,
        host=cfg.get("host", "127.0.0.1"),
        port=int(cfg.get("port", 8000)),
        warmup_requests=int(cfg.get("warmup_requests", 5)),
        repeats=int(cfg.get("repeats", 3)),
        inter_cell_idle_seconds=int(cfg.get("inter_cell_idle_seconds", 60)),
        inter_engine_idle_seconds=int(cfg.get("inter_engine_idle_seconds", 300)),
        request_timeout_seconds=float(cfg.get("request_timeout_seconds", 600)),
        server_ready_timeout_seconds=float(cfg.get("server_ready_timeout_seconds", 300)),
        seed=int(cfg.get("seed", 42)),
        only_engines=args.only,
        resume=args.resume,
        dry_run=args.dry_run,
        skip_thermal_idle=args.no_thermal_idle,
        load_gen=args.load_gen,
        guidellm_bin=args.guidellm_bin,
        guidellm_request_format=args.guidellm_request_format,
    )

    runner = BenchRunner(
        engines=engines,
        model_name=active_model_key,
        model_cfg=model_cfg,
        matrix=matrix,
        run_cfg=run_cfg,
        results=results,
    )

    runner.run()

    if args.dry_run or args.skip_plots:
        return 0

    plots_dir = os.path.join(output_dir, "plots")
    written = render_all(csv_path, plots_dir)
    print("\nResults:", csv_path)
    print("Plots:")
    for p_ in written:
        print(" ", p_)
    return 0


if __name__ == "__main__":
    sys.exit(main())
