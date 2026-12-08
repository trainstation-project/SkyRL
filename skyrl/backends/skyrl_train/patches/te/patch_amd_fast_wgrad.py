"""Faster weight-gradient GEMMs for Transformer Engine linear layers on AMD GPUs.

``SKYRL_AMD_FAST_WGRAD=1``: the weight gradient of a linear layer is ``dW = dY^T X``, a product whose
reduction runs over every token of the micro-batch while its output is only [out, in]. hipBLASLt runs
that shape at 22-51% of the MI355X's peak (the output has too few tiles to occupy the GPU), against
54-60% for the forward and input-gradient products. Computing it as a batched GEMM over token chunks
and summing the partial products in fp32 gets the same result 1.1-2x faster (at 131K tokens:
2560->2560 3.2 -> 1.6 ms, 8192->2560 7.0 -> 3.9 ms).

Only plain bf16 weight-gradient calls are taken (no FP8/FP4, no comm overlap, no fused bias gradient,
at least ``SKYRL_AMD_FAST_WGRAD_MIN_ROWS`` tokens); everything else goes to TE unchanged. The partial
products are rounded to bf16 before they are summed, so the result differs from TE's by rounding
(2.4e-3 relative error against an exact product, 1.7e-3 for TE's single bf16 rounding).
"""

import os

import torch
from loguru import logger

ENABLED = os.environ.get("SKYRL_AMD_FAST_WGRAD", "0") == "1"
MIN_ROWS = int(os.environ.get("SKYRL_AMD_FAST_WGRAD_MIN_ROWS", "32768"))
stats = {"fast": 0, "passed": 0}


def chunked_wgrad(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """dy^T x for x [T, in], dy [T, out], as fp32 [out, in]."""
    T = x.shape[0]
    # Small outputs need more chunks to fill the GPU; large ones pay for every extra partial product.
    chunk = 4096 if x.shape[1] * dy.shape[1] <= 8_000_000 else 16384
    n = max(1, T // chunk)
    rows = (T // n) * n
    c = rows // n
    dw = torch.bmm(dy[:rows].reshape(n, c, -1).transpose(1, 2), x[:rows].reshape(n, c, -1)).float().sum(0)
    if rows < T:
        dw += (dy[rows:].t() @ x[rows:]).float()
    return dw


def _wrap(orig):
    def general_gemm(A, B, *args, **kw):
        if (
            not args
            and kw.get("layout") == "NT"
            and kw.get("grad")
            and kw.get("quantization_params") is None
            and kw.get("bias") is None
            and kw.get("ub") is None
            and kw.get("ub_type") is None
            and kw.get("extra_output") is None
            and not kw.get("gelu")
            and type(A) is torch.Tensor
            and type(B) is torch.Tensor
            and A.dtype == torch.bfloat16
            and B.dtype == torch.bfloat16
            and A.dim() >= 2
            and B.dim() >= 2
            and A.numel() // A.shape[-1] == B.numel() // B.shape[-1]
            and A.numel() // A.shape[-1] >= MIN_ROWS
        ):
            stats["fast"] += 1
            dw = chunked_wgrad(A.reshape(-1, A.shape[-1]), B.reshape(-1, B.shape[-1]))
            alpha = kw.get("alpha", 1.0)
            if alpha != 1.0:
                dw *= alpha
            out = kw.get("out")
            if out is None:
                return dw.to(kw.get("out_dtype") or A.dtype), None, None, None
            if kw.get("accumulate"):
                beta = kw.get("beta")
                if beta is not None and beta != 1.0:
                    out.mul_(beta)
                out.add_(dw)
            else:
                out.copy_(dw)
            return out, None, None, None
        stats["passed"] += 1
        return orig(A, B, *args, **kw)

    general_gemm._skyrl_amd_fast_wgrad = True
    return general_gemm


def patch_amd_fast_wgrad() -> bool:
    """Route TE linear layers' weight-gradient GEMMs through chunked_wgrad. Returns True if installed."""
    if not ENABLED:
        return False
    try:
        from transformer_engine.pytorch.module import layernorm_linear, linear
    except ImportError:
        return False
    for mod in (linear, layernorm_linear):
        if not getattr(mod.general_gemm, "_skyrl_amd_fast_wgrad", False):
            mod.general_gemm = _wrap(mod.general_gemm)
    logger.info(f"AMD fast weight-gradient GEMM installed (min rows {MIN_ROWS})")
    return True
