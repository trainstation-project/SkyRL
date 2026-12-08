"""Causal flash attention for AMD Instinct GPUs (Triton), tuned for long sequences with small heads.

Scope: causal self-attention, grouped-query (GQA) heads, bf16/fp16 inputs, no dropout, no bias, one
document per kernel launch (packed rows are handled by launching per document). Layout is
[tokens, heads, head_dim], the "thd" layout of flash-attn's varlen API.

Why not flash-attn's compiled (Composable Kernel) backward or AOTriton's: on MI355X at 44K-131K
tokens their backward runs 4.5-7x the forward time; the math needs 2.5x. The backward here computes
dQ, dK and dV in one pass (5 matrix products per block pair) and accumulates dQ in fp32 with atomic
adds, since different key blocks contribute to the same query rows.
"""

import json
import os
import time
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _fwd_kernel(
    Q, K, V, O, LSE,
    seqlen, qscale,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_ls,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    PERM=None, HEAD_MAJOR: tl.constexpr = False,
):
    # Later query blocks attend to more keys: launch them first so the tail of the kernel is short programs.
    if HEAD_MAJOR:  # grid (heads, blocks): see _head_perm
        pid_m = tl.num_programs(1) - 1 - tl.program_id(1)
        hq = tl.load(PERM + tl.program_id(0))
    else:
        pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
        hq = tl.program_id(1)
    hk = hq // GROUP
    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < seqlen
    q = tl.load(Q + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    k_base = K + hk * stride_kh
    v_base = V + hk * stride_kh
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    # Key blocks entirely below the diagonal for every row of this query block: no mask.
    n_full = start_m // BLOCK_N
    for j in range(0, n_full):
        offs_n = j * BLOCK_N + tl.arange(0, BLOCK_N)
        kT = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None])
        v = tl.load(v_base + offs_n[:, None] * stride_ks + offs_d[None, :])
        qk = tl.dot(q, kT) * qscale
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    # Key blocks crossing the diagonal.
    end_n = tl.minimum(start_m + BLOCK_M, seqlen)
    for start_n in range(n_full * BLOCK_N, end_n, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seqlen
        kT = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None], mask=mask_n[None, :], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, kT) * qscale
        keep = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        qk = tl.where(keep, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(O + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :], out.to(O.dtype.element_ty), mask=mask_m[:, None])
    # log2 of the row's sum of exp2(scaled scores): the backward subtracts it inside exp2.
    tl.store(LSE + hq + offs_m * stride_ls, m_i + tl.math.log2(l_i), mask=mask_m)


@triton.jit
def _bwd_inner(
    dk, dv, k, v,
    Qh, DOh, DQh, LSEh, DELTAh,
    start_m, num_steps, offs_n, seqlen, qscale, sm_scale,
    stride_qs, stride_ls,
    D: tl.constexpr, BLOCK_M: tl.constexpr, MASK: tl.constexpr, ATOMIC_DQ: tl.constexpr, LOAD_T: tl.constexpr,
):
    offs_d = tl.arange(0, D)
    for i in range(num_steps):
        offs_m = start_m + i * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < seqlen
        qT = tl.load(Qh + offs_m[None, :] * stride_qs + offs_d[:, None], mask=mask_m[None, :], other=0.0)
        do = tl.load(DOh + offs_m[:, None] * stride_qs + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSEh + offs_m * stride_ls, mask=mask_m, other=0.0)
        delta = tl.load(DELTAh + offs_m * stride_ls, mask=mask_m, other=0.0)
        qkT = tl.dot(k, qT)
        pT = tl.math.exp2(qkT * qscale - lse[None, :])
        if MASK:
            keep = (offs_m[None, :] >= offs_n[:, None]) & mask_m[None, :]
            pT = tl.where(keep, pT, 0.0)
        dv += tl.dot(pT.to(do.dtype), do)
        if LOAD_T:
            doT = tl.load(DOh + offs_m[None, :] * stride_qs + offs_d[:, None], mask=mask_m[None, :], other=0.0)
            qS = tl.load(Qh + offs_m[:, None] * stride_qs + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        else:
            doT = tl.trans(do)
            qS = tl.trans(qT)
        dpT = tl.dot(v, doT)
        dsT = (pT * (dpT - delta[None, :])).to(k.dtype)
        dk += tl.dot(dsT, qS)
        if ATOMIC_DQ:
            dq = tl.dot(tl.trans(dsT), k) * sm_scale
            tl.atomic_add(DQh + offs_m[:, None] * stride_qs + offs_d[None, :], dq, mask=mask_m[:, None], sem="relaxed")
    return dk, dv


@triton.jit
def _bwd_kernel(
    Q, K, V, DO, DQ, DK, DV, LSE, DELTA,
    seqlen, qscale, sm_scale,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_ls,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ATOMIC_DQ: tl.constexpr, LOAD_T: tl.constexpr = False,
    PERM=None, HEAD_MAJOR: tl.constexpr = False,
):
    """One query head's contribution to dK and dV of one key block (and, with ATOMIC_DQ, to dQ of
    every later query). DK and DV are per-query-head buffers [S, Hq, D]; the caller sums each group."""
    if HEAD_MAJOR:
        pid_n = tl.program_id(1)
        hq = tl.load(PERM + tl.program_id(0))
    else:
        pid_n = tl.program_id(0)
        hq = tl.program_id(1)
    hk = hq // GROUP
    start_n = pid_n * BLOCK_N
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    mask_n = offs_n < seqlen
    kv_off = hk * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :]
    k = tl.load(K + kv_off, mask=mask_n[:, None], other=0.0)
    v = tl.load(V + kv_off, mask=mask_n[:, None], other=0.0)
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)

    # Query blocks overlapping the diagonal of this key block need the causal mask; later ones do not.
    start_m0 = (start_n // BLOCK_M) * BLOCK_M
    start_m1 = tl.cdiv(start_n + BLOCK_N, BLOCK_M) * BLOCK_M
    n_masked = (start_m1 - start_m0) // BLOCK_M
    n_rest = tl.cdiv(tl.maximum(seqlen - start_m1, 0), BLOCK_M)
    Qh = Q + hq * stride_qh
    DOh = DO + hq * stride_qh
    DQh = DQ + hq * stride_qh
    LSEh = LSE + hq
    DELTAh = DELTA + hq
    dk, dv = _bwd_inner(
        dk, dv, k, v, Qh, DOh, DQh, LSEh, DELTAh,
        start_m0, n_masked, offs_n, seqlen, qscale, sm_scale, stride_qs, stride_ls,
        D, BLOCK_M, True, ATOMIC_DQ, LOAD_T,
    )
    dk, dv = _bwd_inner(
        dk, dv, k, v, Qh, DOh, DQh, LSEh, DELTAh,
        start_m1, n_rest, offs_n, seqlen, qscale, sm_scale, stride_qs, stride_ls,
        D, BLOCK_M, False, ATOMIC_DQ, LOAD_T,
    )
    out_off = hq * stride_qh + offs_n[:, None] * stride_qs + offs_d[None, :]
    tl.store(DV + out_off, dv, mask=mask_n[:, None])
    tl.store(DK + out_off, dk * sm_scale, mask=mask_n[:, None])


@triton.jit
def _bwd_dq_kernel(
    Q, K, V, DO, DQ, LSE, DELTA,
    seqlen, qscale, sm_scale,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_ls,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    LOAD_T: tl.constexpr = False,
    PERM=None, HEAD_MAJOR: tl.constexpr = False,
):
    """dQ for one query block (the no-atomics alternative: pairs with _bwd_kernel(ATOMIC_DQ=False))."""
    if HEAD_MAJOR:
        pid_m = tl.num_programs(1) - 1 - tl.program_id(1)
        hq = tl.load(PERM + tl.program_id(0))
    else:
        pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
        hq = tl.program_id(1)
    hk = hq // GROUP
    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < seqlen
    q_off = hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :]
    q = tl.load(Q + q_off, mask=mask_m[:, None], other=0.0)
    do = tl.load(DO + q_off, mask=mask_m[:, None], other=0.0)
    lse = tl.load(LSE + hq + offs_m * stride_ls, mask=mask_m, other=0.0)
    delta = tl.load(DELTA + hq + offs_m * stride_ls, mask=mask_m, other=0.0)
    k_base = K + hk * stride_kh
    v_base = V + hk * stride_kh
    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    n_full = start_m // BLOCK_N
    for j in range(0, n_full):
        offs_n = j * BLOCK_N + tl.arange(0, BLOCK_N)
        kT = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None])
        vT = tl.load(v_base + offs_n[None, :] * stride_ks + offs_d[:, None])
        p = tl.math.exp2(tl.dot(q, kT) * qscale - lse[:, None])
        dp = tl.dot(do, vT)
        ds = (p * (dp - delta[:, None])).to(kT.dtype)
        if LOAD_T:
            dq += tl.dot(ds, tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :]))
        else:
            dq += tl.dot(ds, tl.trans(kT))
    end_n = tl.minimum(start_m + BLOCK_M, seqlen)
    for start_n in range(n_full * BLOCK_N, end_n, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seqlen
        kT = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None], mask=mask_n[None, :], other=0.0)
        vT = tl.load(v_base + offs_n[None, :] * stride_ks + offs_d[:, None], mask=mask_n[None, :], other=0.0)
        p = tl.math.exp2(tl.dot(q, kT) * qscale - lse[:, None])
        keep = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        p = tl.where(keep, p, 0.0)
        dp = tl.dot(do, vT)
        ds = (p * (dp - delta[:, None])).to(kT.dtype)
        dq += tl.dot(ds, tl.trans(kT))
    tl.store(DQ + q_off, (dq * sm_scale).to(DQ.dtype.element_ty), mask=mask_m[:, None])


# Launch configurations: {"BLOCK_M", "BLOCK_N", "num_warps", "waves_per_eu", "XCD", ...}. "XCD" picks the
# grid layout (see _head_perm): "kv" / "q" head-major, None block-major. Overridable with
# FASTATTN_FWD / FASTATTN_BWD / FASTATTN_BWD_DQ (JSON) for tuning.
# Tuned on MI355X (gfx950) with 40 query / 8 key-value heads of dim 64, bf16 (block sizes x num_warps x
# waves_per_eu x MFMA shape sweeps at 44K tokens; the same settings were the best or within 3% of it at
# 8K, 16K and 131K). Forward + backward: 46 ms at 44K tokens, 406 ms at 131K.
DEFAULT_FWD = {"BLOCK_M": 256, "BLOCK_N": 64, "num_warps": 4, "waves_per_eu": 0, "matrix_instr_nonkdim": 16, "XCD": "kv"}
DEFAULT_BWD = {"BLOCK_M": 32, "BLOCK_N": 256, "num_warps": 4, "waves_per_eu": 0, "matrix_instr_nonkdim": 16,
               "LOAD_T": True, "XCD": "kv"}
DEFAULT_BWD_DQ = {"BLOCK_M": 256, "BLOCK_N": 64, "num_warps": 4, "waves_per_eu": 0, "matrix_instr_nonkdim": 16,
                  "LOAD_T": True, "XCD": "kv"}
DEFAULT_MODE = "split"  # split: dK/dV kernel + dQ kernel; fused: one kernel with atomic dQ (slower)
# Set to a callable(kind, seconds) to time forward ("fwd") and backward ("bwd") with device syncs.
PROFILE_HOOK = None


def _cfg(env: str, default: dict) -> dict:
    cfg = dict(default)
    if os.environ.get(env):
        cfg.update(json.loads(os.environ[env]))
    return cfg


NUM_XCD = 8  # MI300X / MI325X / MI355X: 8 compute dies, each with its own L2; work groups go to them round-robin
_perm_cache = {}


def _head_perm(Hq: int, Hk: int, device, mode: str):
    """Order of query heads along grid dim 0 for the head-major layout.

    Work group i runs on die i % NUM_XCD. With the heads on the fast grid axis and Hq a multiple of
    NUM_XCD, every program of one head lands on one die. "kv" also puts the query heads that share a
    KV head on the same die where the head counts allow it (they read the same K/V); "q" keeps the
    natural order. Returns None when the layout does not apply (the kernels then use the block-major grid).
    """
    if mode in (None, False, 0, "0", "off") or Hq % NUM_XCD:
        return None
    key = (Hq, Hk, str(device), mode)
    if key not in _perm_cache:
        heads = list(range(Hq))
        if mode == "kv":
            group = Hq // Hk
            buckets = [[h for h in heads if (h // group) % NUM_XCD == x] for x in range(NUM_XCD)]
            if len({len(b) for b in buckets}) == 1:
                heads = [buckets[i % NUM_XCD][i // NUM_XCD] for i in range(Hq)]
        _perm_cache[key] = torch.tensor(heads, device=device, dtype=torch.int32)
    return _perm_cache[key]


def _launch(kernel, n_blocks: int, Hq: int, perm, args, kwargs):
    if perm is None:
        kernel[(n_blocks, Hq)](*args, **kwargs)
    else:
        kernel[(Hq, n_blocks)](*args, PERM=perm, HEAD_MAJOR=True, **kwargs)


def _strides(x: torch.Tensor) -> Tuple[int, int]:
    assert x.is_contiguous() and x.dim() == 3
    assert x.numel() < 2**31, "int32 offsets"
    return x.stride(0), x.stride(1)


def attn_forward(q, k, v, sm_scale: float, cfg: Optional[dict] = None, out=None, lse=None):
    """Causal attention over one document. q [S, Hq, D], k/v [S, Hk, D] (contiguous).

    Returns (out [S, Hq, D], lse2 [S, Hq] fp32); writes into ``out`` / ``lse`` when given. lse2 is
    log2 of each row's sum of exp2(scaled scores * log2(e)): only attn_backward can read it.
    """
    cfg = dict(cfg or _cfg("FASTATTN_FWD", DEFAULT_FWD))
    S, Hq, D = q.shape
    Hk = k.shape[1]
    out = torch.empty_like(q) if out is None else out
    lse = torch.empty(S, Hq, device=q.device, dtype=torch.float32) if lse is None else lse
    qs, qh = _strides(q)
    ks, kh = _strides(k)
    _strides(v)
    bm, bn = cfg.pop("BLOCK_M"), cfg.pop("BLOCK_N")
    perm = _head_perm(Hq, Hk, q.device, cfg.pop("XCD", None))
    _launch(_fwd_kernel, triton.cdiv(S, bm), Hq, perm,
            (q, k, v, out, lse, S, sm_scale * LOG2E, qs, qh, ks, kh, Hq),
            dict(GROUP=Hq // Hk, D=D, BLOCK_M=bm, BLOCK_N=bn, **cfg))
    return out, lse


def attn_backward(do, q, k, v, out, lse, sm_scale: float, mode: Optional[str] = None,
                  cfg: Optional[dict] = None, cfg_dq: Optional[dict] = None, dq=None, dk=None, dv=None):
    """Gradients of attn_forward: (dq, dk, dv) in the inputs' dtypes; written into dq/dk/dv when given."""
    mode = mode or os.environ.get("FASTATTN_MODE", DEFAULT_MODE)
    cfg = dict(cfg or _cfg("FASTATTN_BWD", DEFAULT_BWD))
    S, Hq, D = q.shape
    Hk = k.shape[1]
    delta = (out.float() * do.float()).sum(-1)
    qs, qh = _strides(q)
    ks, kh = _strides(k)
    _strides(do)
    dk_h = torch.empty(S, Hq, D, device=q.device, dtype=torch.float32)
    dv_h = torch.empty(S, Hq, D, device=q.device, dtype=torch.float32)
    bm, bn = cfg.pop("BLOCK_M"), cfg.pop("BLOCK_N")
    fused = mode == "fused"
    dq = torch.empty_like(q) if dq is None else dq
    dq_acc = torch.zeros(S, Hq, D, device=q.device, dtype=torch.float32) if fused else dq
    perm = _head_perm(Hq, Hk, q.device, cfg.pop("XCD", None))
    _launch(_bwd_kernel, triton.cdiv(S, bn), Hq, perm,
            (q, k, v, do, dq_acc, dk_h, dv_h, lse, delta, S, sm_scale * LOG2E, sm_scale, qs, qh, ks, kh, Hq),
            dict(GROUP=Hq // Hk, D=D, BLOCK_M=bm, BLOCK_N=bn, ATOMIC_DQ=fused, **cfg))
    dk_sum = dk_h.view(S, Hk, Hq // Hk, D).sum(2)
    dv_sum = dv_h.view(S, Hk, Hq // Hk, D).sum(2)
    del dk_h, dv_h
    if dk is None:
        dk, dv = dk_sum.to(k.dtype), dv_sum.to(v.dtype)
    else:
        dk.copy_(dk_sum)
        dv.copy_(dv_sum)
    if fused:
        dq.copy_(dq_acc)
    else:
        cfg_dq = dict(cfg_dq or _cfg("FASTATTN_BWD_DQ", DEFAULT_BWD_DQ))
        bm, bn = cfg_dq.pop("BLOCK_M"), cfg_dq.pop("BLOCK_N")
        _strides(dq)
        perm = _head_perm(Hq, Hk, q.device, cfg_dq.pop("XCD", None))
        _launch(_bwd_dq_kernel, triton.cdiv(S, bm), Hq, perm,
                (q, k, v, do, dq, lse, delta, S, sm_scale * LOG2E, sm_scale, qs, qh, ks, kh, Hq),
                dict(GROUP=Hq // Hk, D=D, BLOCK_M=bm, BLOCK_N=bn, **cfg_dq))
    return dq, dk, dv


def _bounds(cu_seqlens, total: int):
    if cu_seqlens is None:
        return [0, total]
    return cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else list(cu_seqlens)


def varlen_forward(q, k, v, cu_seqlens, sm_scale: float):
    """attn_forward for documents packed along dim 0. Inputs must be contiguous. Returns (out, lse2)."""
    bounds = _bounds(cu_seqlens, q.shape[0])
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[0], q.shape[1], device=q.device, dtype=torch.float32)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            attn_forward(q[a:b], k[a:b], v[a:b], sm_scale, out=out[a:b], lse=lse[a:b])
    if bounds[-1] < q.shape[0]:  # padding after the last document
        out[bounds[-1]:] = 0
        lse[bounds[-1]:] = 0
    return out, lse


def varlen_backward(do, q, k, v, out, lse, cu_seqlens, sm_scale: float, dq=None, dk=None, dv=None):
    """attn_backward for documents packed along dim 0. Returns (dq, dk, dv); fills dq/dk/dv when given."""
    bounds = _bounds(cu_seqlens, q.shape[0])
    do = do.contiguous()
    dq = torch.empty_like(q) if dq is None else dq
    dk = torch.empty_like(k) if dk is None else dk
    dv = torch.empty_like(v) if dv is None else dv
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            attn_backward(do[a:b], q[a:b], k[a:b], v[a:b], out[a:b], lse[a:b], sm_scale, dq=dq[a:b], dk=dk[a:b], dv=dv[a:b])
    if bounds[-1] < q.shape[0]:
        dq[bounds[-1]:] = 0
        dk[bounds[-1]:] = 0
        dv[bounds[-1]:] = 0
    return dq, dk, dv


# Activation recompute: a checkpointed layer runs its forward twice, once without a graph and once
# more right before its backward. Attention is most of that forward at long context, and its second
# run only reproduces (out, lse). When STASH_PROBE() says the caller is in the first, graph-free pass
# of a checkpoint, the result is kept and the recompute pass picks it up instead of launching the
# kernel again. Entries are keyed by a fingerprint of the inputs (the recomputed inputs are bitwise
# the same), cost ~0.7 GB per 131K-token call, and are released by the matching recompute.
STASH_PROBE = None
# For checkpoint implementations whose first pass runs with grad enabled (torch.utils.checkpoint with
# use_reentrant=False): keep the result of every differentiable call until a call with the same inputs
# takes it. Only for training loops where every attention call is checkpointed; anything else leaves
# entries behind until STASH_MAX_ENTRIES evicts them.
STASH_ALWAYS = False
STASH_MAX_ENTRIES = 256
_stash = {}
stash_stats = {"put": 0, "hit": 0, "miss": 0, "evicted": 0}


def _fingerprint(q, k, v):
    parts = []
    for x in (q, k, v):
        flat = x.reshape(-1)
        parts.append(flat[:: max(1, flat.numel() // 61)][:61])
    sample = torch.cat(parts).float()
    return (tuple(q.shape), tuple(k.shape)) + tuple(sample.tolist())


def _stash_put(key, out, lse):
    while len(_stash) >= STASH_MAX_ENTRIES:  # recomputes that never came (or never matched)
        _stash.pop(next(iter(_stash)))
        stash_stats["evicted"] += 1
    _stash[key] = (out, lse)
    stash_stats["put"] += 1


class _CausalAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, sm_scale):
        if PROFILE_HOOK is not None:
            torch.cuda.synchronize()
            t = time.perf_counter()
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        hit = key = None
        if _stash or STASH_ALWAYS:
            key = _fingerprint(q, k, v)
            hit = _stash.pop(key, None)
            stash_stats["hit" if hit is not None else "miss"] += 1
        out, lse = hit if hit is not None else varlen_forward(q, k, v, cu_seqlens, sm_scale)
        if hit is None and STASH_ALWAYS:
            _stash_put(key, out, lse)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.cu_seqlens = _bounds(cu_seqlens, q.shape[0])
        ctx.sm_scale = sm_scale
        if PROFILE_HOOK is not None:
            torch.cuda.synchronize()
            PROFILE_HOOK("fwd", time.perf_counter() - t)
        return out

    @staticmethod
    def backward(ctx, do):
        if PROFILE_HOOK is not None:
            torch.cuda.synchronize()
            t = time.perf_counter()
        q, k, v, out, lse = ctx.saved_tensors
        grads = varlen_backward(do, q, k, v, out, lse, ctx.cu_seqlens, ctx.sm_scale)
        if PROFILE_HOOK is not None:
            torch.cuda.synchronize()
            PROFILE_HOOK("bwd", time.perf_counter() - t)
        return (*grads, None, None)


def causal_attn_varlen(q, k, v, cu_seqlens=None, sm_scale: Optional[float] = None):
    """Differentiable causal attention over documents packed along dim 0 ([T, H, D], flash-attn's varlen layout)."""
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    if STASH_PROBE is not None and not torch.is_grad_enabled() and STASH_PROBE():
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out, lse = varlen_forward(q, k, v, cu_seqlens, float(sm_scale))
        _stash_put(_fingerprint(q, k, v), out, lse)
        return out
    return _CausalAttn.apply(q, k, v, cu_seqlens, float(sm_scale))


def causal_attn(q, k, v, sm_scale: Optional[float] = None):
    """Differentiable causal attention over one document in [S, H, D] layout."""
    return causal_attn_varlen(q, k, v, None, sm_scale)
