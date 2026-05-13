# MLX Inference Engine Benchmark

Compares MLX-based LLM serving engines on Apple Silicon — latency, throughput
under concurrency, peak memory. Engine-agnostic harness over OpenAI-compatible
`/v1/chat/completions`.

**Tested on**: M1 Max, 64 GB unified memory, macOS. Mileage will vary elsewhere.

## Sample output

A two-cell smoke test on `mlx-lm` + Qwen3-8B-4bit (128-token prompt, 64-token
output) is checked in under [`results-smoke/`](./results-smoke/):

| concurrency | TTFT p50 | ITL p50 | decode_tps (per req) | throughput_tps (aggregate) | peak RSS |
|---|---|---|---|---|---|
| 1 | 697 ms | 19.4 ms | 51.6 tok/s | 33.4 tok/s | 4.6 GB |
| 4 | 2134 ms | 62 ms | 16.0 tok/s | 41.8 tok/s | 4.6 GB |

`mlx-lm` has no continuous batching: going 1→4 concurrent shares GPU bandwidth,
so per-request decode collapses while aggregate throughput barely grows. Peak
RSS is dominated by the model weights and is independent of concurrency. See
the four PNGs in `results-smoke/plots/` for the chart layouts the full matrix
produces.

## Engines

| Engine | Install | Notes |
|---|---|---|
| `mlx-lm` | `pip install mlx-lm` | Reference implementation |
| `vllm-mlx` | `pip install vllm-mlx` | Continuous batching enabled |
| `swiftlm` | clone https://github.com/SharpAI/SwiftLM, build | Binary expected at `./SwiftLM/swiftlm` |
| `llama-cpp` | `brew install llama.cpp` | Reads GGUF (not the same quant as MLX 4-bit) |
| `ollama` | `brew install ollama` (≥ 0.19, MLX backend) | Spawns a child runner process |

## Model

- MLX engines: `mlx-community/Qwen3-8B-4bit`
- llama.cpp: `./models/Qwen3-8B-Q4_K_M.gguf` — download separately
- Ollama: `qwen3:8b` (pulled automatically on engine start)
- Tokenizer for prompt construction: `Qwen/Qwen3-8B`

Optional 30B-A3B MoE comparison: edit `config.yaml`, set `active_model` and add
the MoE model entry, then restrict engines via `--only mlx-lm --only vllm-mlx --only swiftlm`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Install the engines you want to test. The harness skips any that fail to start.

# Optional: keep system awake, disable Spotlight on the bench dir.
caffeinate -dimsu &
mdutil -d "$PWD"
```

## Running

```bash
# Smoke test — verify everything works (~2 min after model is cached)
python bench.py --config config-smoke.yaml --no-thermal-idle

# Same, but use guidellm as the load generator (open-loop arrivals, better stats)
# Requires a separate Python 3.12/3.13 venv with `guidellm` installed.
python bench.py --config config-smoke.yaml --no-thermal-idle \
  --load-gen guidellm --guidellm-bin .venv-guidellm/bin/guidellm

# Full matrix
python bench.py --config config.yaml

# Dry run — print plan without launching
python bench.py --config config.yaml --dry-run

# Single engine — useful for debugging one stack at a time
python bench.py --config config.yaml --only mlx-lm

# Resume after interruption — skip cells already in CSV
python bench.py --config config.yaml --resume

# Render plots from an existing CSV
python bench.py --plot-only --csv results/results.csv
```

Results land in `./results/`:
- `results.csv` — one row per (engine, prompt_len, concurrency, repeat)
- `logs/<engine>.log` — server stdout/stderr
- `plots/*.png` — the four plots

## Matrix

- Prompt lengths: 128, 2048, 8192 tokens
- Output: 256 tokens, `temperature=0`
- Concurrency: 1, 2, 4, 8, 16
- 5 warmup requests + 3 repeats per cell
- 60s idle between cells, 5min idle between engines (thermal management)

## Metrics

| Column | Meaning |
|---|---|
| `ttft_p50_ms` / `ttft_p95_ms` | Time from request send to first content delta |
| `itl_p50_ms` / `itl_p95_ms` | Inter-token latency — gap between successive stream chunks |
| `decode_tps` | Per-request decode tokens/sec, median across the cell |
| `throughput_tps` | Aggregate output tokens/sec across all concurrent requests |
| `peak_rss_gb` | Peak RSS of server process **plus children** (matters for Ollama) |
| `model_load_seconds` | Wall time from process spawn to first `200` on the readiness endpoint |
| `errors` | Request errors in this cell |

## Load generators

The harness ships with two load-generation backends, selected via `--load-gen`:

- **`builtin`** (default) — a small async httpx client (`bench/client.py`). Launches N
  concurrent requests, waits for all to finish, captures TTFT from the first
  streamed token. Closed-loop: future requests start when the current cell ends.
- **`guidellm`** — shells out to [guidellm](https://github.com/vllm-project/guidellm)
  for each cell. Open-loop: requests are issued continuously at the target
  concurrency level. Better statistical rigor (more requests per cell, percentile
  math vetted upstream), and shows true sustained throughput rather than burst
  behavior.

Setup for guidellm path:

```bash
# guidellm needs Python 3.12 or 3.13 — NOT 3.14 (silent setup failure).
python3.12 -m venv .venv-guidellm
.venv-guidellm/bin/pip install guidellm
```

Two gotchas on macOS that the harness handles for you:
- macOS Python forks crash in `_scproxy` when an HTTP client looks up system
  proxies. The adapter sets `NO_PROXY=*` and `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`
  on every guidellm invocation.
- For reasoning models (Qwen3, DeepSeek-R1, o1-style), guidellm only watches
  `delta.content` and misses `delta.reasoning`, reporting TTFT=0. The adapter
  defaults to `--request-format /v1/completions` which bypasses the chat template
  and the thinking mode entirely. Override with `--guidellm-request-format` if
  benchmarking a non-reasoning model where the chat template matters.

## Caveats

- **MLX 4-bit ≠ Q4_K_M.** MLX quant is a uniform 4-bit affine; llama.cpp Q4_K_M
  is a block-wise k-quant with mixed precision. Quality differs; perf comparisons
  are between *available real-world options*, not equivalent quantizations.
- **Thermals.** M1 Max throttles under sustained load. The 60s inter-cell idle
  and 5min inter-engine idle help; pass `--no-thermal-idle` to skip them but
  expect tail-end numbers to drift. Run on AC power.
- **Prefix caching.** vLLM-style engines reuse KV for shared prefixes. The
  workload builder prepends a unique `[Request #...]` token to every prompt in
  a cell so prefix caching cannot inflate aggregate throughput. The 8192-token
  cells flag this in the `notes` column.
- **Output token counting.** Pulled from the streamed `usage` block when the
  server returns one. Falls back to tokenizing the response with the HF
  tokenizer, then to per-chunk counting. The first two paths are reliable;
  the last is a rough estimate.
- **Ollama RSS.** Ollama forks a runner process that owns the model weights;
  the sampler walks `psutil.children(recursive=True)` so this is captured.

## Implementation map

```
bench.py            CLI entrypoint
bench/engines.py    Subprocess lifecycle: start, wait_ready, stop (SIGTERM→SIGKILL)
bench/workload.py   Token-exact prompt construction from ShareGPT
bench/client.py     Async streaming OpenAI client; TTFT/ITL capture
bench/memory.py     1Hz RSS sampler (process + children)
bench/runner.py     Orchestration: warmup → matrix × repeats with idle gaps
bench/results.py    CSV schema + resume support
bench/plot.py       Four matplotlib charts
```

## Out of scope

Quality eval (perplexity, MMLU), multi-machine setups, quantization sweeps,
non-LLM modalities (VLM/audio/embeddings).
