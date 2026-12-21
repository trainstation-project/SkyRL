"""The ROCm SDPA replacement must match flash-attn: outputs and gradients, GQA, two packed sequences."""

import pytest
import torch

from skyrl.backends.skyrl_train.gpu_platform import is_rocm

pytestmark = pytest.mark.skipif(not (is_rocm() and torch.cuda.is_available()), reason="ROCm GPU only")


def test_sdpa_matches_flash_attn():
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    from skyrl.backends.skyrl_train.patches.te.rocm_sdpa import (
        use_sdpa_for_flash_attn_on_rocm,
    )

    flash_attn = backends.flash_attn_varlen_func
    try:
        use_sdpa_for_flash_attn_on_rocm()
        sdpa = backends.flash_attn_varlen_func
        assert sdpa is not flash_attn
        torch.manual_seed(0)
        lengths, n = [0, 700, 2048], 2048
        cu = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        q, k, v = (torch.randn(n, h, 256, device="cuda", dtype=torch.bfloat16) for h in (16, 4, 4))
        grad = torch.randn_like(q)
        results = []
        for attention in (flash_attn, sdpa):
            qkv = [x.clone().requires_grad_() for x in (q, k, v)]
            out = attention(*qkv, cu, cu, n, n, 0.0, softmax_scale=None, causal=True, window_size=(-1, 0))
            out = out.view_as(grad)
            out.backward(grad)
            results.append([out.detach()] + [x.grad for x in qkv])
        for expected, actual in zip(*results):
            assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.01
    finally:
        backends.flash_attn_varlen_func = flash_attn
