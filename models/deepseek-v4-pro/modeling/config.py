from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Tuple


def _strip_jsonc_comments(text: str) -> str:
    """Strip // line comments so configs can carry inline annotations."""
    return re.sub(r"^\s*//.*$", "", text, flags=re.MULTILINE)


@dataclass
class ModelConfig:
    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_layers: int
    n_hash_layers: int
    n_heads: int
    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    score_func: str
    route_scale: float
    swiglu_limit: float
    q_lora_rank: int
    head_dim: int
    rope_head_dim: int
    o_groups: int
    o_lora_rank: int
    window_size: int
    original_seq_len: int
    rope_theta: float
    rope_factor: float
    beta_fast: int
    beta_slow: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    hc_mult: int
    hc_sinkhorn_iters: int
    compress_rope_theta: float
    compress_ratios: Tuple[int, ...]

    # Optional with defaults
    dtype: str = "fp8"
    scale_fmt: str = "ue8m0"
    expert_dtype: str = "fp4"
    scale_dtype: str = "fp8"
    norm_eps: float = 1e-6
    hc_eps: float = 1e-6
    max_batch_size: int = 4
    max_seq_len: int = 4096

    @staticmethod
    def from_json(path: str) -> ModelConfig:
        with open(path) as f:
            d = json.loads(_strip_jsonc_comments(f.read()))
        return ModelConfig(
            vocab_size=d["vocab_size"],
            dim=d["dim"],
            moe_inter_dim=d["moe_inter_dim"],
            n_layers=d["n_layers"],
            n_hash_layers=d["n_hash_layers"],
            n_heads=d["n_heads"],
            n_routed_experts=d["n_routed_experts"],
            n_shared_experts=d.get("n_shared_experts", 1),
            n_activated_experts=d["n_activated_experts"],
            score_func=d["score_func"],
            route_scale=d["route_scale"],
            swiglu_limit=d.get("swiglu_limit", 0.0),
            q_lora_rank=d["q_lora_rank"],
            head_dim=d["head_dim"],
            rope_head_dim=d["rope_head_dim"],
            o_groups=d["o_groups"],
            o_lora_rank=d["o_lora_rank"],
            window_size=d["window_size"],
            original_seq_len=d.get("original_seq_len", 0),
            rope_theta=d.get("rope_theta", 10000.0),
            rope_factor=d.get("rope_factor", 1.0),
            beta_fast=d.get("beta_fast", 32),
            beta_slow=d.get("beta_slow", 1),
            index_n_heads=d.get("index_n_heads", 64),
            index_head_dim=d.get("index_head_dim", 128),
            index_topk=d.get("index_topk", 512),
            hc_mult=d.get("hc_mult", 4),
            hc_sinkhorn_iters=d.get("hc_sinkhorn_iters", 20),
            compress_rope_theta=d.get("compress_rope_theta", 160000.0),
            compress_ratios=tuple(d["compress_ratios"]),
            dtype=d.get("dtype", "bf16"),
            scale_fmt=d.get("scale_fmt"),
            expert_dtype=d.get("expert_dtype"),
            scale_dtype=d.get("scale_dtype", "fp32"),
        )


# Layer type classification
LAYER_HASH_HCA = "hash_hca"      # hash routing, ratio=128
LAYER_HASH_CSA = "hash_csa"      # hash routing, ratio=4
LAYER_SCORE_HCA = "score_hca"    # score routing, ratio=128
LAYER_SCORE_CSA = "score_csa"    # score routing, ratio=4
LAYER_MTP_SWA = "mtp_swa"        # MTP, ratio=0

ALL_LAYER_TYPES = [LAYER_HASH_HCA, LAYER_HASH_CSA, LAYER_SCORE_HCA, LAYER_SCORE_CSA, LAYER_MTP_SWA]


def get_layer_type(config: ModelConfig, layer_id: int) -> str:
    """Return the layer type for a given layer_id (0-indexed for main layers)."""
    ratio = config.compress_ratios[layer_id]
    is_hash = layer_id < config.n_hash_layers

    if is_hash:
        if ratio == 4:
            return LAYER_HASH_CSA
        return LAYER_HASH_HCA
    else:
        if ratio == 0:
            return LAYER_MTP_SWA
        if ratio == 4:
            return LAYER_SCORE_CSA
        return LAYER_SCORE_HCA


def get_layer_representatives(config: ModelConfig) -> dict[str, list[int]]:
    """Return {layer_type: [list of layer_ids]} mapping."""
    result = {lt: [] for lt in ALL_LAYER_TYPES}
    for i in range(config.n_layers):
        lt = get_layer_type(config, i)
        result[lt].append(i)
    # MTP block
    result[LAYER_MTP_SWA].append(config.n_layers)
    return result


def get_unique_layer_ids(config: ModelConfig) -> dict[str, int]:
    """Return {layer_type: first representative layer_id}."""
    reps = get_layer_representatives(config)
    return {lt: ids[0] for lt, ids in reps.items() if ids}
