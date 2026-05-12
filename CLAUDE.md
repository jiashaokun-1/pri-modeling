# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository purpose

Operator-level performance modeling for DeepSeek V4 Pro (1.6T params, 49B activated). Given a model config + parallel strategy (TP/DP/PP/EP), produces a forward/backward computation graph where every node has shape, dtype, FLOPs, and communication volume. Runs purely on CPU — no GPU, no `tilelang`, no `fast_hadamard_transform` required.

## Common commands

All commands run from `models/deepseek-v4-pro/`.

```bash
# Forward only, single-rank
python -m modeling.cli --config inference/config.json --batch-size 4 --seq-len 4096 --output summary

# Forward + backward, with TP and EP
python -m modeling.cli --config inference/config.json --batch-size 4 --seq-len 4096 \
    --tp 8 --ep 8 --direction both --output summary

# JSON dump (for downstream tooling)
python -m modeling.cli --config inference/config.json --batch-size 2 --seq-len 128 --output json > graph.json

# Excel dump → outputs/<model>-excel.xlsx (override dir with --output-dir)
python -m modeling.cli --config inference/config.json --batch-size 4 --seq-len 4096 \
    --tp 8 --ep 8 --direction both --output excel
```

`--direction` ∈ `forward | backward | both`, `--output` ∈ `text | json | summary | excel`. `--ep 0` means EP follows TP. Supported parallel knobs: `--tp`, `--dp`, `--pp`, `--ep`. With `--output excel`, the filename is fixed to `<model>-excel.xlsx` (model name = parent dir of `--config`); `--direction both` produces 4 sheets (Operators + Summary × forward/backward).

There is no test suite, lint config, or build step — this is a single-CLI Python tool with one runtime dep (`torch >= 2.1`). `--output excel` additionally needs `openpyxl >= 3.1`. The `inference/requirements.txt` lists `tilelang` etc., but **the modeling tool deliberately avoids these** by stubbing kernels (see below).

## Top-level layout

- `models/deepseek-v4-pro/inference/` — **read-only** reference: the actual DeepSeek V4 inference code (`model.py`, `kernel.py`, `convert.py`, `generate.py`, `config.json`). The modeling tool imports `inference.model` to instantiate the network for tracing. Don't edit this to make modeling work — fix the modeling layer instead.
- `models/deepseek-v4-pro/modeling/` — the modeling tool (CLI, tracer, graph IR, parallel transforms).
- `docs/` — architecture & kernel notes (`deepseek_v4_architecture.md`, `deepseek_v4_kernel_analysis.md`, `deepseek_v4_fused_ops.md`). Authoritative source for per-operator FLOPs targets that the tracer is validated against. `deepseek_v4_fused_ops.md` specifically explains the two-layer "fused op" model — TileLang kernels in `inference/kernel.py` ↔ pattern matches in `tracer._group_aten_nodes()` — and is the right reference when adding a new fused-op pattern.
- `plans/deepseek_v4_modeling_plan.md` — design rationale for the modeling tool.

## Architecture: how a graph gets built

The pipeline (driven by `cli.py` → `forward.py` → `tracer.py`):

1. **`fake_kernels.install_fake_kernels()`** monkey-patches before any `inference.model` import:
   - Replaces the `kernel` module's 6 tilelang functions (`act_quant`, `fp4_act_quant`, `fp8_gemm`, `fp4_gemm`, `sparse_attn`, `hc_split_sinkhorn`) with FakeTensor-compatible stubs. Critically, `fp8_gemm`/`fp4_gemm` route through `torch.mm` so `make_fx` captures `aten.mm.default` nodes — that's how expert GEMM FLOPs become visible.
   - Stubs `fast_hadamard_transform` if absent.
   - No-ops `torch.distributed` so `world_size=1` works without init.
2. **`tracer.create_model()`** instantiates the full `Transformer` on CPU with `world_size=1`, `rank=0`, dtypes derived from config.
3. **`tracer.trace_block()`** uses `make_fx` + `FakeTensorMode` to trace one representative block per layer type at small dims (`_TRACE_B=2, _TRACE_S=128` — must stay ≤ `window_size=128` to avoid kv-cache branches).
4. **`tracer._group_aten_nodes()`** pattern-matches the ~250–300 ATen nodes per layer down to ~80–280 high-level `Operator`s (RMSNorm = `pow→mean→add→rsqrt`; FP8/FP4 quant = `new_empty × 2`; Sinkhorn = `new_empty × 3` square; RoPE = `view_as_complex … view_as_real`; etc.).
5. **`forward.build_forward_graph()`** assembles the full graph: embedding → `hc_expand` → repeated layer blocks (with FLOPs scaled by `count × tokens_scale` where `tokens_scale = (B*S) / (_TRACE_B * _TRACE_S)`) → `hc_head` → final norm → head linear.
6. **`parallel.apply_parallel()`** rewrites GEMM shapes/FLOPs by parallel kind and inserts comm ops. Column-parallel set: `wq_b`, `wo_a`, `indexer_wq_b`, `indexer_proj`. Row-parallel set: `wo_b`. PP adds `pp_send_*`/`pp_recv_*` at stage boundaries (volume = `B·S·hc_mult·dim·2 bytes`, since hidden state has `hc_mult=4` copies).
7. **`backward.build_backward_graph()`** mirrors forward in reverse topo order; each GEMM `Y=X@W` becomes two backward GEMMs (`grad_X`, `grad_W`), giving the documented ~2× forward FLOPs.

Output formatting lives in `serialize.py` (text table / JSON / summary / Excel via `openpyxl`).

## Layer-type dedup model

61 main layers + 1 MTP block dedup to 5 types, classified by `config.get_layer_type(layer_id)` from `(layer_id < n_hash_layers, compress_ratios[layer_id])`:

| Type | Routing | KV ratio | Special |
|------|---------|----------|---------|
| `hash_hca` | hash | 128 | Compressor |
| `hash_csa` | hash | 4 | Compressor + Indexer |
| `score_hca` | score (SqrtSoftplus+Top-k) | 128 | Compressor |
| `score_csa` | score | 4 | Compressor + Indexer |
| `mtp_swa` | score | 0 (SWA, window=128) | `e_proj` + `h_proj` |

`get_layer_representatives(config)` returns `{type → [layer_ids]}`; the tracer traces one representative per type and replays its ops with `count = len(layer_ids)`. The MTP block is appended as `layer_id == n_layers`.

## Working in this codebase

- **Editing `inference/model.py` is generally the wrong fix.** That code is upstream reference; if tracing fails, prefer a stub in `fake_kernels.py` or a pattern in `tracer._group_aten_nodes()`.
- **Trace dimensions are intentionally small.** `_TRACE_B=2, _TRACE_S=128` keeps the trace below `window_size=128` so kv-cache code paths don't fire. FLOPs are linearly scaled to user-requested `B,S` via `tokens_scale`. If you change these, audit the kv-cache logic in `inference/model.py` first.
- **Per-op FLOPs are validated against `docs/deepseek_v4_architecture.md` §9.1.** The README's "FLOPs Validation" table lists the contract — `wq_a/wq_b/wkv/wo_a/wo_b/expert_w*` should match the documented values. If your change shifts these, fix it or update the doc with reasoning.
- **Backward FLOPs ≈ 2× forward** is a sanity invariant; large deviations usually mean a forward op has the wrong `M/N/K` in `params`.
- **Adding a new parallel-aware GEMM** requires updating `_is_column_parallel` / `_is_row_parallel` name lists in `parallel.py` (matched as `name == n` or `name.endswith("_" + n)`).
- The CLI prints a per-layer-type summary at the end (`L<type>_<op>` named ops); use `--output summary` for totals (FLOPs, memory, comm volume).
