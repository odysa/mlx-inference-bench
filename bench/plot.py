"""Generate the four spec'd plots from results CSV. Median across repeats."""

from __future__ import annotations

import logging
import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

log = logging.getLogger(__name__)


def _load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Drop startup-failure rows (concurrency==0 sentinels) and crashed cells.
    df = df[df["concurrency"] > 0].copy()
    return df


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Median across repeats per (engine, prompt_tokens, concurrency)."""
    grouped = df.groupby(["engine", "prompt_tokens", "concurrency"], as_index=False).median(
        numeric_only=True
    )
    return grouped


def _engine_colors(engines: List[str]) -> dict:
    cmap = plt.get_cmap("tab10")
    return {e: cmap(i % 10) for i, e in enumerate(sorted(engines))}


def throughput_vs_concurrency(df: pd.DataFrame, out_path: str) -> None:
    if df.empty:
        log.warning("no data for throughput plot")
        return
    prompts = sorted(df["prompt_tokens"].unique())
    engines = sorted(df["engine"].unique())
    colors = _engine_colors(engines)

    fig, axes = plt.subplots(1, len(prompts), figsize=(5 * len(prompts), 4.5), sharey=True)
    if len(prompts) == 1:
        axes = [axes]

    for ax, pt in zip(axes, prompts):
        sub = df[df["prompt_tokens"] == pt]
        for eng in engines:
            es = sub[sub["engine"] == eng].sort_values("concurrency")
            if es.empty:
                continue
            ax.plot(es["concurrency"], es["throughput_tps"], marker="o", label=eng, color=colors[eng])
        ax.set_title(f"prompt = {pt} tokens")
        ax.set_xlabel("concurrency")
        ax.set_xscale("log", base=2)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("aggregate output tokens/sec")
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle("Throughput vs concurrency (median of repeats)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def ttft_p95_vs_concurrency(df: pd.DataFrame, out_path: str) -> None:
    if df.empty:
        log.warning("no data for TTFT plot")
        return
    prompts = sorted(df["prompt_tokens"].unique())
    engines = sorted(df["engine"].unique())
    colors = _engine_colors(engines)

    fig, axes = plt.subplots(1, len(prompts), figsize=(5 * len(prompts), 4.5), sharey=True)
    if len(prompts) == 1:
        axes = [axes]

    for ax, pt in zip(axes, prompts):
        sub = df[df["prompt_tokens"] == pt]
        for eng in engines:
            es = sub[sub["engine"] == eng].sort_values("concurrency")
            if es.empty:
                continue
            ax.plot(es["concurrency"], es["ttft_p95_ms"], marker="o", label=eng, color=colors[eng])
        ax.set_title(f"prompt = {pt} tokens")
        ax.set_xlabel("concurrency")
        ax.set_xscale("log", base=2)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("TTFT p95 (ms)")
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle("Time-to-first-token p95 vs concurrency")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def peak_memory_by_engine(df: pd.DataFrame, out_path: str) -> None:
    if df.empty:
        log.warning("no data for memory plot")
        return
    # Peak across the entire engine run, not per cell.
    raw = df.groupby("engine", as_index=False)["peak_rss_gb"].max()
    raw = raw.sort_values("peak_rss_gb", ascending=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(raw["engine"], raw["peak_rss_gb"], color=[_engine_colors(raw["engine"].tolist())[e] for e in raw["engine"]])
    ax.set_ylabel("peak RSS (GB)")
    ax.set_title("Peak resident set size by engine (incl. children)")
    for b, v in zip(bars, raw["peak_rss_gb"]):
        if pd.notna(v):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def decode_tps_single_stream(df: pd.DataFrame, out_path: str) -> None:
    sub = df[df["concurrency"] == 1]
    if sub.empty:
        log.warning("no concurrency=1 rows for decode-tps plot")
        return

    prompts = sorted(sub["prompt_tokens"].unique())
    engines = sorted(sub["engine"].unique())
    colors = _engine_colors(engines)

    import numpy as np

    x = np.arange(len(engines))
    width = 0.8 / max(1, len(prompts))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, pt in enumerate(prompts):
        vals = [
            sub[(sub["engine"] == eng) & (sub["prompt_tokens"] == pt)]["decode_tps"].median()
            for eng in engines
        ]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width=width, label=f"prompt={pt}")
    ax.set_xticks(x)
    ax.set_xticklabels(engines, rotation=20, ha="right")
    ax.set_ylabel("decode tokens/sec (single stream, median)")
    ax.set_title("Single-stream decode TPS by engine")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_all(csv_path: str, out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    df = _load(csv_path)
    agg = _aggregate(df)

    paths = {
        "throughput_vs_concurrency.png": throughput_vs_concurrency,
        "ttft_p95_vs_concurrency.png": ttft_p95_vs_concurrency,
        "peak_memory_by_engine.png": peak_memory_by_engine,
        "decode_tps_single_stream.png": decode_tps_single_stream,
    }
    written: List[str] = []
    for name, fn in paths.items():
        p = os.path.join(out_dir, name)
        fn(agg, p)
        if os.path.exists(p):
            written.append(p)
            log.info("wrote %s", p)
    return written
