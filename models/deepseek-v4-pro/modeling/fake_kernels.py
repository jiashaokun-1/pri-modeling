"""Fake implementations for tilelang-compiled kernels and hadamard_transform.

These allow torch.fx to trace through the model on CPU without GPU or tilelang.
Each fake function returns tensors with the correct shape/dtype but no real data.
"""
from __future__ import annotations

import sys
import os
from typing import Any
from unittest.mock import MagicMock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode


# Track whether we've installed fakes
_installed = False


def install_fake_kernels():
    """Monkey-patch kernel functions and hadamard_transform with fake implementations.

    Must be called before importing model.py or tracing.
    """
    global _installed
    if _installed:
        return
    _installed = True

    # Patch the 'kernel' module before anyone imports it
    _install_kernel_module()

    # Patch fast_hadamard_transform if not installed
    _install_hadamard()

    # Patch torch.distributed to work without init
    _install_fake_dist()


def _install_kernel_module():
    """Create a fake 'kernel' module with stub functions that work with FakeTensors."""
    import types
    kernel_module = types.ModuleType("kernel")
    kernel_module.__file__ = "<fake_kernel>"

    def _fake_act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        N = x.size(-1)
        if inplace:
            return x
        y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        s = x.new_empty(*x.size()[:-1], N // block_size, dtype=scale_dtype)
        return y, s

    def _fake_fp4_act_quant(x, block_size=32, inplace=False):
        N = x.size(-1)
        if inplace:
            return x
        y = x.new_empty(*x.shape[:-1], N // 2, dtype=torch.float4_e2m1fn_x2)
        s = x.new_empty(*x.size()[:-1], N // block_size, dtype=torch.float8_e8m0fnu)
        return y, s

    def _fake_fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
        # Go through torch.mm so make_fx captures aten.mm.default with correct shapes.
        # a is fp8 from act_quant, b is fp8 weights. Use bf16 proxy for mm compatibility.
        K = a.size(-1)
        N = b.size(0)
        orig_shape = a.shape[:-1]
        proxy_w = torch.empty(N, K, dtype=torch.bfloat16)
        a_bf16 = a.to(torch.bfloat16).reshape(-1, K)
        out = torch.mm(a_bf16, proxy_w.t())
        return out.reshape(*orig_shape, N)

    def _fake_fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
        # Same as fp8_gemm: use torch.mm for FX visibility.
        K = a.size(-1)
        N = b.size(0)
        orig_shape = a.shape[:-1]
        proxy_w = torch.empty(N, K, dtype=torch.bfloat16)
        a_bf16 = a.to(torch.bfloat16).reshape(-1, K)
        out = torch.mm(a_bf16, proxy_w.t())
        return out.reshape(*orig_shape, N)

    def _fake_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        return torch.empty_like(q)

    def _fake_hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        b, s, _ = mixes.size()
        pre = mixes.new_empty(b, s, hc_mult)
        post = mixes.new_empty(b, s, hc_mult)
        comb = mixes.new_empty(b, s, hc_mult, hc_mult)
        return pre, post, comb

    kernel_module.act_quant = _fake_act_quant
    kernel_module.fp4_act_quant = _fake_fp4_act_quant
    kernel_module.fp8_gemm = _fake_fp8_gemm
    kernel_module.fp4_gemm = _fake_fp4_gemm
    kernel_module.sparse_attn = _fake_sparse_attn
    kernel_module.hc_split_sinkhorn = _fake_hc_split_sinkhorn

    sys.modules["kernel"] = kernel_module


def _install_hadamard():
    """Patch fast_hadamard_transform if not available."""
    if "fast_hadamard_transform" not in sys.modules:
        import types
        mod = types.ModuleType("fast_hadamard_transform")
        mod.__file__ = "<fake_hadamard>"

        def _fake_hadamard(x, scale=1.0):
            return torch.empty_like(x)

        mod.hadamard_transform = _fake_hadamard
        sys.modules["fast_hadamard_transform"] = mod


def _install_fake_dist():
    """Make torch.distributed calls no-ops when world_size=1."""
    import torch.distributed as dist

    if not hasattr(dist, '_orig_is_initialized'):
        dist._orig_is_initialized = dist.is_initialized
        dist._orig_get_world_size = dist.get_world_size
        dist._orig_get_rank = dist.get_rank

    dist.is_initialized = lambda: True
    dist.get_world_size = lambda: 1
    dist.get_rank = lambda: 0

    _patch_all_reduce()
    _patch_all_gather()


def _patch_all_reduce():
    """Patch dist.all_reduce to be a no-op."""
    import torch.distributed as dist
    if not hasattr(dist, '_orig_all_reduce'):
        dist._orig_all_reduce = dist.all_reduce
    dist.all_reduce = lambda *args, **kwargs: None


def _patch_all_gather():
    """Patch dist.all_gather to copy tensor into each output."""
    import torch.distributed as dist
    if not hasattr(dist, '_orig_all_gather'):
        dist._orig_all_gather = dist.all_gather

    def _fake_all_gather(output_list, tensor, *args, **kwargs):
        for t in output_list:
            t.copy_(tensor)

    dist.all_gather = _fake_all_gather
