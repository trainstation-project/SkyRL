"""Route Transformer Engine's FlashAttention-2 calls to SkyRL's Triton kernels on AMD GPUs.

``SKYRL_AMD_FAST_ATTN``:
  ``1``        causal self-attention goes to ``amd_fastattn`` (forward + split backward tuned for
               MI355X); anything it does not cover (dropout, windows, cross attention, non-causal)
               falls through to the installed flash-attn.
  ``profile``  keeps the installed flash-attn kernels but times their forward and backward, to
               measure attention's share of a training step.
  unset / ``0``  no change.

``SKYRL_AMD_FAST_ATTN_STASH`` (default ``1``): with activation recompute, reuse each attention output
from the checkpoint's graph-free pass instead of recomputing it (costs memory, saves one forward).

``SKYRL_AMD_FAST_ATTN_HK_LIB``: path to the compiled extension of AMD's Primus-Turbo
(``primus_turbo/pytorch/_C*.so``). When set, documents of ~10K tokens and longer run on its HipKittens
gfx950 kernels, which are 1.15-1.2x faster there than the Triton ones; shorter documents and shapes
those kernels do not take stay on Triton. Only the library's registered ops are used.

``SKYRL_AMD_FAST_ATTN_PROFILE=1`` also times the ``1`` mode. Timing synchronizes the device around
every attention call, so use it for measurement runs only.
"""

import os
import time

import torch
from loguru import logger

MODE = os.environ.get("SKYRL_AMD_FAST_ATTN", "0")
PROFILE = MODE == "profile" or os.environ.get("SKYRL_AMD_FAST_ATTN_PROFILE", "0") == "1"
REPORT_EVERY = int(os.environ.get("SKYRL_AMD_FAST_ATTN_REPORT_EVERY", "400"))
# Under activation recompute, keep each attention output from the graph-free pass so the recompute
# pass does not run the forward kernel again (see amd_fastattn.STASH_PROBE). ~28 GB per 131K-token row.
STASH = os.environ.get("SKYRL_AMD_FAST_ATTN_STASH", "1") == "1"
_state = {}

_stats = {"fwd_s": 0.0, "bwd_s": 0.0, "fwd_calls": 0, "bwd_calls": 0, "t0": None, "fallback": 0}


def _tick(kind: str, seconds: float) -> None:
    now = time.perf_counter()
    if _stats["t0"] is None:
        _stats["t0"] = now
    _stats[f"{kind}_s"] += seconds
    _stats[f"{kind}_calls"] += 1
    if kind == "fwd" and _stats["fwd_calls"] % REPORT_EVERY == 0:
        wall = now - _stats["t0"]
        attn = _stats["fwd_s"] + _stats["bwd_s"]
        logger.info(
            f"attention profile (mode={MODE}, pid={os.getpid()}): fwd {_stats['fwd_s']:.1f}s in {_stats['fwd_calls']} calls, "
            f"bwd {_stats['bwd_s']:.1f}s in {_stats['bwd_calls']} calls, attention {attn:.1f}s of {wall:.1f}s wall "
            f"({100 * attn / max(wall, 1e-9):.1f}%), fallbacks {_stats['fallback']}, "
            f"stash {getattr(_state.get('fa'), 'stash_stats', None)}"
        )


class _TimedStock(torch.autograd.Function):
    """The installed flash-attn call as one autograd node, so its backward can be timed."""

    @staticmethod
    def forward(ctx, q, k, v, call):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.enable_grad():
            q_, k_, v_ = (x.detach().requires_grad_() for x in (q, k, v))
            out = call(q_, k_, v_)
        torch.cuda.synchronize()
        _tick("fwd", time.perf_counter() - t)
        ctx.inner = (q_, k_, v_, out)
        return out.detach()

    @staticmethod
    def backward(ctx, do):
        q_, k_, v_, out = ctx.inner
        torch.cuda.synchronize()
        t = time.perf_counter()
        grads = torch.autograd.grad(out, (q_, k_, v_), do)
        torch.cuda.synchronize()
        _tick("bwd", time.perf_counter() - t)
        ctx.inner = None
        return (*grads, None)


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def patch_amd_fast_attention() -> bool:
    """Install the wrappers. Returns True if TE's flash-attn entry points were replaced."""
    if MODE in ("", "0"):
        return False
    try:
        from transformer_engine.pytorch.attention.dot_product_attention import backends
    except ImportError:
        return False
    if getattr(backends, "_skyrl_amd_fast_attn", False):
        return True
    orig_varlen = backends.flash_attn_varlen_func
    orig_func = backends.flash_attn_func
    if orig_varlen is None or orig_func is None:
        logger.warning("SKYRL_AMD_FAST_ATTN is set but Transformer Engine has no FlashAttention-2 backend loaded")
        return False

    from skyrl.backends.skyrl_train.patches.te import amd_fastattn as fa

    fa.PROFILE_HOOK = _tick if PROFILE else None
    if STASH:
        try:
            from megatron.core.tensor_parallel.random import is_checkpointing

            fa.STASH_PROBE = is_checkpointing
        except ImportError:
            pass
    hk_lib = os.environ.get("SKYRL_AMD_FAST_ATTN_HK_LIB")
    if hk_lib:
        fa.HK_LIB = hk_lib
    _state["fa"] = fa

    def covered(q, k, v, dropout_p, causal, kwargs) -> bool:
        ok = (
            MODE == "1"
            and causal
            and not dropout_p
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.shape[-1] == k.shape[-1] == v.shape[-1]
            and _is_pow2(q.shape[-1])
            and q.shape[-2] % k.shape[-2] == 0
            and kwargs.get("alibi_slopes") is None
            and kwargs.get("block_table") is None
            and tuple(kwargs.get("window_size") or (-1, -1)) in ((-1, -1), (-1, 0))
        )
        if not ok and MODE == "1":
            _stats["fallback"] += 1
        return ok

    def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
               softmax_scale=None, causal=False, **kwargs):
        if covered(q, k, v, dropout_p, causal, kwargs) and torch.equal(cu_seqlens_q, cu_seqlens_k):
            return fa.causal_attn_varlen(q, k, v, cu_seqlens_q, softmax_scale)

        def call(q_, k_, v_):
            return orig_varlen(q_, k_, v_, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p,
                               softmax_scale=softmax_scale, causal=causal, **kwargs)

        return _TimedStock.apply(q, k, v, call) if PROFILE else call(q, k, v)

    def func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        if covered(q, k, v, dropout_p, causal, kwargs) and q.shape[1] == k.shape[1]:
            return torch.stack([fa.causal_attn(q[b], k[b], v[b], softmax_scale) for b in range(q.shape[0])])

        def call(q_, k_, v_):
            return orig_func(q_, k_, v_, dropout_p, softmax_scale=softmax_scale, causal=causal, **kwargs)

        return _TimedStock.apply(q, k, v, call) if PROFILE else call(q, k, v)

    # Low-level entry points, used by TE's context-parallel attention. Only the all-to-all variant
    # (cp_comm_type="a2a": each rank attends over the full sequence for a slice of the heads) passes
    # causal=True with equal cu_seqlens; the ring (p2p) variant calls with chunked K/V and falls through.
    orig_varlen_fwd = backends._flash_attn_varlen_fwd
    orig_varlen_bwd = backends._flash_attn_varlen_bwd

    def low_covered(q, k, v, cu_q, cu_k, dropout_p, causal, kwargs) -> bool:
        kw = dict(kwargs)
        kw["window_size"] = (kw.get("window_size_left", -1), kw.get("window_size_right", -1))
        return covered(q, k, v, dropout_p, causal, kw) and not kw.get("softcap") and torch.equal(cu_q, cu_k)

    def varlen_fwd(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                   softmax_scale=None, causal=False, **kwargs):
        if not low_covered(q, k, v, cu_seqlens_q, cu_seqlens_k, dropout_p, causal, kwargs):
            return orig_varlen_fwd(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p,
                                   softmax_scale, causal=causal, **kwargs)
        if PROFILE:
            torch.cuda.synchronize()
            t = time.perf_counter()
        out, lse = fa.varlen_forward(q.contiguous(), k.contiguous(), v.contiguous(), cu_seqlens_q, float(softmax_scale))
        if PROFILE:
            torch.cuda.synchronize()
            _tick("fwd", time.perf_counter() - t)
        # A third dimension marks the log-sum-exp as amd_fastattn's (log2 units, [T, H]): flash-attn's is 2-D.
        return out, lse.unsqueeze(-1), None, None

    def varlen_bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                   max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        if softmax_lse.dim() != 3:
            return orig_varlen_bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv, cu_seqlens_q, cu_seqlens_k,
                                   max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal, **kwargs)
        if PROFILE:
            torch.cuda.synchronize()
            t = time.perf_counter()
        fa.varlen_backward(dout, q.contiguous(), k.contiguous(), v.contiguous(), out.contiguous(),
                           softmax_lse.squeeze(-1), cu_seqlens_q, float(softmax_scale), dq=dq, dk=dk, dv=dv)
        if PROFILE:
            torch.cuda.synchronize()
            _tick("bwd", time.perf_counter() - t)
        return None

    if MODE == "1" and orig_varlen_fwd is not None:
        backends._flash_attn_varlen_fwd = varlen_fwd
        backends._flash_attn_varlen_bwd = varlen_bwd
    backends.flash_attn_varlen_func = varlen
    backends.flash_attn_func = func
    backends._skyrl_amd_fast_attn = True
    logger.info(f"AMD fast attention: mode={MODE}, profile={PROFILE}, stash={fa.STASH_PROBE is not None}, hipkittens={bool(fa.HK_LIB)}")
    return True
