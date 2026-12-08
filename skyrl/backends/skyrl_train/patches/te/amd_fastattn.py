"""Causal flash attention for AMD Instinct GPUs (Triton), tuned for long sequences with small heads.

Scope: causal self-attention, grouped-query (GQA) heads, bf16/fp16 inputs, no dropout, no bias.
Layout is [tokens, heads, head_dim], the "thd" layout of flash-attn's varlen API; a packed row of
documents is one launch per kernel (a block table tells each program which document it works on).

Why not flash-attn's compiled (Composable Kernel) backward or AOTriton's: on MI355X at 44K-131K
tokens their backward runs 4.5-7x the forward time; the math needs 2.5x. The backward here computes
dQ, dK and dV in one pass (5 matrix products per block pair) and accumulates dQ in fp32 with atomic
adds, since different key blocks contribute to the same query rows.
"""

import json
import math
import os
import time
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _fwd_running(
    q, k_base, v_base, offs_m, seqlen, n_full, end_n, todo, qscale, stride_ks,
    D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Key loop with a running row maximum (the usual online softmax): exact for any scores.
    Returns (acc, l_i, m_i) with out = acc / l_i and lse2 = m_i + log2(l_i). ``todo`` = 0 skips it."""
    offs_d = tl.arange(0, D)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    # Key blocks entirely below the diagonal for every row of this query block: no mask.
    for j in range(0, n_full * todo):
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
    for start_n in range(n_full * BLOCK_N * todo, end_n * todo, BLOCK_N):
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
    return acc, l_i, m_i


@triton.jit
def _fwd_kernel(
    Q, K, V, O, LSE, BLK,
    qscale,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_ls,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    PERM=None, HEAD_MAJOR: tl.constexpr = False, FIXED: tl.constexpr = False, REDO: tl.constexpr = False,
):
    """Forward for one query block of one head: out and lse2 (log2 of the row's sum of exp2 scores).

    FIXED=False keeps a running row maximum (the usual online softmax).

    FIXED=True uses a fixed reference per row instead: the row's own score (query i with key i, always
    inside the causal window), so the row's sum is >= 1 and cannot underflow, and nothing in the key
    loop depends on earlier blocks: no row-max reduction, no rescaling of the accumulators, and the
    row sums come from the matrix units (P @ ones) like the output. 17% faster at 131K tokens. The
    price is range: a score more than ~66 nats above the row's own score would leave fp32, and a
    block where that happens is recomputed with the running maximum before it is stored. (Fixed
    reference and matrix-unit row sums follow the HipKittens gfx950 kernel in AMD's Primus-Turbo.)

    REDO=True is the repair pass behind another backend's forward: a program does nothing unless one
    of its rows carries a non-finite lse, the marker for a row that backend could not represent.
    """
    if HEAD_MAJOR:  # grid (heads, blocks): see _head_perm
        blk = tl.program_id(1)
        hq = tl.load(PERM + tl.program_id(0))
    else:
        blk = tl.program_id(0)
        hq = tl.program_id(1)
    # One row of the block table per query block of every document: (first token, length, block index).
    doc = tl.load(BLK + 3 * blk)
    seqlen = tl.load(BLK + 3 * blk + 1)
    pid_m = tl.load(BLK + 3 * blk + 2)
    Q = Q + doc * stride_qs
    K = K + doc * stride_ks
    V = V + doc * stride_ks
    O = O + doc * stride_qs
    LSE = LSE + doc * stride_ls
    hk = hq // GROUP
    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < seqlen
    q = tl.load(Q + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    k_base = K + hk * stride_kh
    v_base = V + hk * stride_kh
    n_full = start_m // BLOCK_N
    end_n = tl.minimum(start_m + BLOCK_M, seqlen)
    o_ptrs = O + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :]
    l_ptrs = LSE + hq + offs_m * stride_ls

    if FIXED:
        k_self = tl.load(k_base + offs_m[:, None] * stride_ks + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        m_i = tl.sum(q.to(tl.float32) * k_self.to(tl.float32), 1) * qscale
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
        lacc = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        ones = tl.full([BLOCK_N, 16], 1.0, dtype=Q.dtype.element_ty)
        for j in range(0, n_full):
            offs_n = j * BLOCK_N + tl.arange(0, BLOCK_N)
            kT = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None])
            v = tl.load(v_base + offs_n[:, None] * stride_ks + offs_d[None, :])
            pb = tl.math.exp2(tl.dot(q, kT) * qscale - m_i[:, None]).to(v.dtype)
            lacc = tl.dot(pb, ones, lacc)
            acc += tl.dot(pb, v)
        for start_n in range(n_full * BLOCK_N, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seqlen
            kT = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None], mask=mask_n[None, :], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            p = tl.math.exp2(tl.dot(q, kT) * qscale - m_i[:, None])
            keep = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
            pb = tl.where(keep, p, 0.0).to(v.dtype)
            lacc = tl.dot(pb, ones, lacc)
            acc += tl.dot(pb, v)
        l_i = tl.sum(lacc, 1) * 0.0625
        # Past 2^96 (or NaN) the products feeding the output are not safely inside fp32: redo the block.
        todo = tl.max(tl.where(l_i < 7.9e28, 0, 1), 0)
        acc2, l2, m2 = _fwd_running(q, k_base, v_base, offs_m, seqlen, n_full, end_n, todo, qscale, stride_ks, D, BLOCK_M, BLOCK_N)
        out = tl.where(todo > 0, acc2 / l2[:, None], acc / l_i[:, None])
        lse = tl.where(todo > 0, m2 + tl.math.log2(l2), m_i + tl.math.log2(l_i))
        tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=mask_m[:, None])
        tl.store(l_ptrs, lse, mask=mask_m)
    else:
        if REDO:
            prev = tl.load(l_ptrs, mask=mask_m, other=0.0)
            todo = tl.max(tl.where(tl.abs(prev) < 3.0e38, 0, 1), 0)  # NaN and inf both fail the compare
            mask_o = mask_m & (todo > 0)
        else:
            todo = 1
            mask_o = mask_m
        acc, l_i, m_i = _fwd_running(q, k_base, v_base, offs_m, seqlen, n_full, end_n, todo, qscale, stride_ks, D, BLOCK_M, BLOCK_N)
        tl.store(o_ptrs, (acc / l_i[:, None]).to(O.dtype.element_ty), mask=mask_o[:, None])
        tl.store(l_ptrs, m_i + tl.math.log2(l_i), mask=mask_o)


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
    Q, K, V, DO, DQ, DK, DV, LSE, DELTA, BLK,
    qscale, sm_scale,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_ls,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ATOMIC_DQ: tl.constexpr, LOAD_T: tl.constexpr = False,
    PERM=None, HEAD_MAJOR: tl.constexpr = False,
):
    """One query head's contribution to dK and dV of one key block (and, with ATOMIC_DQ, to dQ of
    every later query). DK and DV are per-query-head buffers [S, Hq, D]; the caller sums each group."""
    if HEAD_MAJOR:
        blk = tl.program_id(1)
        hq = tl.load(PERM + tl.program_id(0))
    else:
        blk = tl.program_id(0)
        hq = tl.program_id(1)
    doc = tl.load(BLK + 3 * blk)
    seqlen = tl.load(BLK + 3 * blk + 1)
    pid_n = tl.load(BLK + 3 * blk + 2)
    Q = Q + doc * stride_qs
    DO = DO + doc * stride_qs
    DQ = DQ + doc * stride_qs
    DK = DK + doc * stride_qs
    DV = DV + doc * stride_qs
    K = K + doc * stride_ks
    V = V + doc * stride_ks
    LSE = LSE + doc * stride_ls
    DELTA = DELTA + doc * stride_ls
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
    Q, K, V, DO, DQ, LSE, DELTA, BLK,
    qscale, sm_scale,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_ls,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    LOAD_T: tl.constexpr = False,
    PERM=None, HEAD_MAJOR: tl.constexpr = False,
):
    """dQ for one query block (the no-atomics alternative: pairs with _bwd_kernel(ATOMIC_DQ=False))."""
    if HEAD_MAJOR:
        blk = tl.program_id(1)
        hq = tl.load(PERM + tl.program_id(0))
    else:
        blk = tl.program_id(0)
        hq = tl.program_id(1)
    doc = tl.load(BLK + 3 * blk)
    seqlen = tl.load(BLK + 3 * blk + 1)
    pid_m = tl.load(BLK + 3 * blk + 2)
    Q = Q + doc * stride_qs
    DO = DO + doc * stride_qs
    DQ = DQ + doc * stride_qs
    K = K + doc * stride_ks
    V = V + doc * stride_ks
    LSE = LSE + doc * stride_ls
    DELTA = DELTA + doc * stride_ls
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


@triton.jit
def _delta_kernel(O, DO, DELTA, n_rows, D: tl.constexpr, BLOCK: tl.constexpr):
    """delta[row] = sum_d out[row, d] * dout[row, d] in fp32, rows = tokens x heads (the softmax-Jacobian term)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_rows
    ptrs = offs[:, None] * D + tl.arange(0, D)[None, :]
    o = tl.load(O + ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(DO + ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + offs, tl.sum(o * do, 1), mask=mask)


def _delta(out, do):
    T, Hq, D = out.shape
    delta = torch.empty(T, Hq, device=out.device, dtype=torch.float32)
    _delta_kernel[(triton.cdiv(T * Hq, 512),)](out, do, delta, T * Hq, D=D, BLOCK=512)
    return delta


# Launch configurations: {"BLOCK_M", "BLOCK_N", "num_warps", "waves_per_eu", "XCD", ...}. "XCD" picks the
# grid layout (see _head_perm): "kv" / "q" head-major, None block-major. Overridable with
# FASTATTN_FWD / FASTATTN_BWD / FASTATTN_BWD_DQ (JSON) for tuning.
# Tuned on MI355X (gfx950) with 40 query / 8 key-value heads of dim 64, bf16 (block sizes x num_warps x
# waves_per_eu x MFMA shape sweeps at 44K tokens; the same settings were the best or within 3% of it at
# 8K, 16K and 131K). Forward + backward: 46 ms at 44K tokens, 406 ms at 131K.
DEFAULT_FWD = {"BLOCK_M": 256, "BLOCK_N": 64, "num_warps": 4, "waves_per_eu": 0, "matrix_instr_nonkdim": 16, "XCD": "kv", "REF": "self"}
DEFAULT_BWD = {"BLOCK_M": 32, "BLOCK_N": 256, "num_warps": 4, "waves_per_eu": 0, "matrix_instr_nonkdim": 16,
               "LOAD_T": True, "XCD": "kv"}
DEFAULT_BWD_DQ = {"BLOCK_M": 256, "BLOCK_N": 64, "num_warps": 4, "waves_per_eu": 0, "matrix_instr_nonkdim": 16,
                  "LOAD_T": True, "XCD": "kv"}
FIXED_REF_MIN_TOKENS = 8192  # documents shorter than this use the running-maximum forward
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


_table_cache = {}


def _block_table(segs, block: int, device, order: str):
    """int32 [n_blocks, 3] rows of (document's first token, document length, block index in the document),
    one per ``block``-token block of every document in ``segs`` (a tuple of (first token, end) pairs),
    so a single launch covers a whole packed row.

    Rows are ordered by decreasing work, so the tail of the launch is short programs: ``"query"`` blocks
    late in a document attend to the most keys, ``"key"`` blocks early in a document are attended by
    the most queries.
    """
    key = (segs, block, str(device), order)
    table = _table_cache.get(key)
    if table is None:
        rows = []
        for a, b in segs:
            n = -(-(b - a) // block)
            rows += [(a, b - a, i, i if order == "query" else n - 1 - i) for i in range(n)]
        rows.sort(key=lambda r: -r[3])
        table = torch.tensor([r[:3] for r in rows], dtype=torch.int32, device=device).reshape(-1, 3)
        if len(_table_cache) >= 256:
            _table_cache.clear()
        _table_cache[key] = table
    return table


def _launch(kernel, n_blocks: int, Hq: int, perm, args, kwargs):
    if perm is None:
        kernel[(n_blocks, Hq)](*args, **kwargs)
    else:
        kernel[(Hq, n_blocks)](*args, PERM=perm, HEAD_MAJOR=True, **kwargs)


def _strides(x: torch.Tensor) -> Tuple[int, int]:
    assert x.is_contiguous() and x.dim() == 3
    assert x.numel() < 2**31, "int32 offsets"
    return x.stride(0), x.stride(1)


# Optional second backend: the HipKittens gfx950 kernels AMD ships in Primus-Turbo (hand-written
# HIP, K/V staged through LDS once per work group). On one MI355X they run a 131K-token document
# 1.2x faster than the Triton kernels above, but take one dense document per call, bf16 only, and
# keep no running maximum in the softmax. They are used per document from HK_MIN_TOKENS up when
# HK_LIB names Primus-Turbo's compiled extension (primus_turbo/pytorch/_C*.so); the library is
# loaded for its registered ops only, so Primus-Turbo does not have to be importable.
HK_LIB = os.environ.get("FASTATTN_HK_LIB", "")
HK_MIN_TOKENS = int(os.environ.get("FASTATTN_HK_MIN_TOKENS", "10240"))  # break-even with the Triton kernels is ~8K
HK_LSE_RANGE = (-60.0, 66.0)  # natural-log lse outside this is too close to fp32's limits for a zero reference
_hk = {}
HK_CHECK = int(os.environ.get("FASTATTN_HK_CHECK", "0"))
hk_stats = {"fwd": 0, "bwd": 0, "checks": 0}


def _hk_ops(D: int, dtype):
    """Primus-Turbo's HipKittens ops for this head dim, or None when not configured / not applicable."""
    if not HK_LIB or dtype is not torch.bfloat16 or D not in (64, 128):
        return None
    if "ops" not in _hk:
        try:
            torch.ops.load_library(HK_LIB)
            ops = torch.ops.primus_turbo_cpp_extension
            names = ("FWD_Q", "FWD_KV", "DQ_Q", "DQ_KV", "DKDV_Q", "DKDV_KV", "PREP_Q")
            _hk["blocks"] = {d: dict(zip(names, (int(x) for x in ops.hk_attn_block_sizes(d)))) for d in (64, 128)}
            _hk["ops"] = ops
        except Exception as e:  # a missing or mismatched build must not take training down
            import warnings

            warnings.warn(f"fastattn: HipKittens backend disabled, could not load {HK_LIB}: {e}")
            _hk["ops"] = None
    return _hk["ops"]


def _up(n: int, m: int) -> int:
    return -(-n // m) * m


def _hk_in(t, n: int):
    """[S, H, D] -> the kernels' [n, 1, H, D], zero-padded past S (a view when S == n)."""
    if t.shape[0] == n:
        return t.unsqueeze(1)
    p = t.new_zeros((n, 1) + tuple(t.shape[1:]))
    p[: t.shape[0], 0] = t
    return p


def _hk_forward(ops, q, k, v, sm_scale: float, out, lse):
    """One document through hk_attn_fwd; out [S, Hq, D] and lse [S, Hq] (this module's log2 form) are filled."""
    S, Hq, D = q.shape
    blk = _hk["blocks"][D]
    sq, skv = _up(S, blk["FWD_Q"]), _up(S, blk["FWD_KV"])
    o = out.unsqueeze(1) if sq == S else torch.empty((sq, 1, Hq, D), device=q.device, dtype=q.dtype)
    l = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    op = ops.hk_attn_fwd_d64 if D == 64 else ops.hk_attn_fwd_d128
    op(_hk_in(q, sq), _hk_in(k, skv), _hk_in(v, skv), o, l, S, S, 1, Hq, k.shape[1], -1, float(sm_scale))
    if sq != S:
        out.copy_(o[:S, 0])
    l = l[0, :, 0, :S].t()
    ok = (l > HK_LSE_RANGE[0]) & (l < HK_LSE_RANGE[1])
    lse.copy_(torch.where(ok, l * LOG2E, float("inf")))
    hk_stats["fwd"] += 1


def _hk_backward(ops, do, q, k, v, out, lse, sm_scale: float, dq, dk, dv):
    """One document through hk_attn_bwd; dq/dk/dv are filled."""
    S, Hq, D = q.shape
    Hk = k.shape[1]
    blk = _hk["blocks"][D]
    sq = _up(S, math.lcm(blk["FWD_Q"], blk["DQ_Q"], blk["DKDV_Q"], blk["PREP_Q"]))
    skv = _up(S, math.lcm(blk["FWD_KV"], blk["DQ_KV"], blk["DKDV_KV"]))
    l = torch.zeros((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    l[0, :, 0, :S] = (lse * (1.0 / LOG2E)).t()
    gq = dq.unsqueeze(1) if sq == S else torch.empty((sq, 1, Hq, D), device=q.device, dtype=q.dtype)
    gk = dk.unsqueeze(1) if skv == S else torch.empty((skv, 1, Hk, D), device=q.device, dtype=k.dtype)
    gv = dv.unsqueeze(1) if skv == S else torch.empty((skv, 1, Hk, D), device=q.device, dtype=k.dtype)
    delta = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    lneg = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    n_split = int(ops.hk_attn_dkdv_head_split(D, S, S, 1, Hq, Hk, -1))
    if n_split not in (1, 2, 4, 5, 8):
        n_split = 1
    while n_split > 1 and n_split * skv * Hk * D * 2 >= 2**32:
        n_split //= 2
    if n_split > 1:  # workspace for the kernel's partial sums over the GQA group
        wsk = torch.empty((n_split * skv, 1, Hk, D), device=q.device, dtype=k.dtype)
        wsv = torch.empty_like(wsk)
    else:
        wsk = wsv = gk
    op = ops.hk_attn_bwd_d64 if D == 64 else ops.hk_attn_bwd_d128
    op(_hk_in(q, sq), _hk_in(k, skv), _hk_in(v, skv), _hk_in(out, sq), _hk_in(do, sq), gq, gk, gv, l, delta, lneg,
       wsk, wsv, S, S, 1, Hq, Hk, -1, float(sm_scale), n_split)
    if sq != S:
        dq.copy_(gq[:S, 0])
    if skv != S:
        dk.copy_(gk[:S, 0])
        dv.copy_(gv[:S, 0])
    hk_stats["bwd"] += 1


def _dense_rows(q, k, v, do, sm_scale: float, r0: int, r1: int):
    """fp32 reference for query rows [r0, r1) of one document: (out, dq) for those rows. Diagnostics only."""
    G = q.shape[1] // k.shape[1]
    rows = torch.arange(r0, r1, device=q.device)[:, None]
    cols = torch.arange(r1, device=q.device)[None, :]
    outs, dqs = [], []
    for h in range(q.shape[1]):
        kh, vh = k[:r1, h // G].float(), v[:r1, h // G].float()
        qh, doh = q[r0:r1, h].float(), do[r0:r1, h].float()
        p = torch.softmax((qh @ kh.t() * sm_scale).masked_fill_(cols > rows, float("-inf")), -1)
        o = p @ vh
        ds = p * (doh @ vh.t() - (doh * o).sum(-1, keepdim=True))
        outs.append(o)
        dqs.append(ds @ kh * sm_scale)
    return torch.stack(outs, 1), torch.stack(dqs, 1)


def _split_segments(bounds, S: int, D: int, dtype, backend: Optional[str]):
    """Documents of a packed row as (first token, end) pairs: (ops, all, those for HipKittens, those for Triton)."""
    bounds = bounds or [0, S]
    segs = tuple((a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a)
    ops = None if backend == "triton" else _hk_ops(D, dtype)
    if ops is None:
        return None, segs, (), segs
    hk = tuple(s for s in segs if s[1] - s[0] >= HK_MIN_TOKENS)
    return ops, segs, hk, tuple(s for s in segs if s[1] - s[0] < HK_MIN_TOKENS)


def attn_forward(q, k, v, sm_scale: float, cfg: Optional[dict] = None, out=None, lse=None, bounds=None,
                 backend: Optional[str] = None):
    """Causal attention over documents packed along dim 0. q [T, Hq, D], k/v [T, Hk, D] (contiguous).

    ``bounds`` lists the documents' token boundaries ([0, T] when omitted: one document); tokens outside
    them are left untouched. Returns (out [T, Hq, D], lse2 [T, Hq] fp32); writes into ``out`` / ``lse``
    when given. lse2 is log2 of each row's sum of exp2(scaled scores * log2(e)): only attn_backward
    can read it. ``backend="triton"`` keeps every document on the Triton kernels.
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
    fixed = cfg.pop("REF", "max") == "self"
    ops, segs, hk_segs, tri_segs = _split_segments(bounds, S, D, q.dtype, backend)
    tail = (sm_scale * LOG2E, qs, qh, ks, kh, Hq)
    kwargs = dict(GROUP=Hq // Hk, D=D, BLOCK_M=bm, BLOCK_N=bn, **cfg)
    for a, b in hk_segs:
        _hk_forward(ops, q[a:b], k[a:b], v[a:b], sm_scale, out[a:b], lse[a:b])
    if hk_segs:  # repair pass: rows HipKittens could not represent (lse = inf) are recomputed here
        table = _block_table(hk_segs, bm, q.device, "query")
        _launch(_fwd_kernel, table.shape[0], Hq, perm, (q, k, v, out, lse, table) + tail, dict(REDO=True, **kwargs))
    # The fixed-reference variant wins from ~6K tokens per document; below that its extra setup costs more.
    for use_fixed in (True, False):
        part = tuple(s for s in tri_segs if (fixed and s[1] - s[0] >= FIXED_REF_MIN_TOKENS) == use_fixed)
        if part:
            table = _block_table(part, bm, q.device, "query")
            _launch(_fwd_kernel, table.shape[0], Hq, perm, (q, k, v, out, lse, table) + tail, dict(FIXED=use_fixed, **kwargs))
    return out, lse


def attn_backward(do, q, k, v, out, lse, sm_scale: float, mode: Optional[str] = None,
                  cfg: Optional[dict] = None, cfg_dq: Optional[dict] = None, dq=None, dk=None, dv=None, bounds=None,
                  backend: Optional[str] = None):
    """Gradients of attn_forward: (dq, dk, dv) in the inputs' dtypes; written into dq/dk/dv when given."""
    mode = mode or os.environ.get("FASTATTN_MODE", DEFAULT_MODE)
    cfg = dict(cfg or _cfg("FASTATTN_BWD", DEFAULT_BWD))
    S, Hq, D = q.shape
    Hk = k.shape[1]
    ops, segs, hk_segs, tri_segs = _split_segments(bounds, S, D, q.dtype, backend)
    dq = torch.empty_like(q) if dq is None else dq
    dk = torch.empty_like(k) if dk is None else dk
    dv = torch.empty_like(v) if dv is None else dv
    if tri_segs:
        delta = _delta(out, do)
        qs, qh = _strides(q)
        ks, kh = _strides(k)
        _strides(do)
        dk_h = torch.empty(S, Hq, D, device=q.device, dtype=torch.float32)
        dv_h = torch.empty(S, Hq, D, device=q.device, dtype=torch.float32)
        bm, bn = cfg.pop("BLOCK_M"), cfg.pop("BLOCK_N")
        fused = mode == "fused"
        dq_acc = torch.zeros(S, Hq, D, device=q.device, dtype=torch.float32) if fused else dq
        perm = _head_perm(Hq, Hk, q.device, cfg.pop("XCD", None))
        table = _block_table(tri_segs, bn, q.device, "key")
        _launch(_bwd_kernel, table.shape[0], Hq, perm,
                (q, k, v, do, dq_acc, dk_h, dv_h, lse, delta, table, sm_scale * LOG2E, sm_scale, qs, qh, ks, kh, Hq),
                dict(GROUP=Hq // Hk, D=D, BLOCK_M=bm, BLOCK_N=bn, ATOMIC_DQ=fused, **cfg))
        # Whole-row reductions: tokens outside the Triton documents hold garbage here and are written afterwards.
        dk.copy_(dk_h.view(S, Hk, Hq // Hk, D).sum(2))
        dv.copy_(dv_h.view(S, Hk, Hq // Hk, D).sum(2))
        del dk_h, dv_h
        if fused:
            dq.copy_(dq_acc)
        else:
            cfg_dq = dict(cfg_dq or _cfg("FASTATTN_BWD_DQ", DEFAULT_BWD_DQ))
            bm, bn = cfg_dq.pop("BLOCK_M"), cfg_dq.pop("BLOCK_N")
            _strides(dq)
            perm = _head_perm(Hq, Hk, q.device, cfg_dq.pop("XCD", None))
            table = _block_table(tri_segs, bm, q.device, "query")
            _launch(_bwd_dq_kernel, table.shape[0], Hq, perm,
                    (q, k, v, do, dq, lse, delta, table, sm_scale * LOG2E, sm_scale, qs, qh, ks, kh, Hq),
                    dict(GROUP=Hq // Hk, D=D, BLOCK_M=bm, BLOCK_N=bn, **cfg_dq))
    for a, b in hk_segs:
        _hk_backward(ops, do[a:b], q[a:b], k[a:b], v[a:b], out[a:b], lse[a:b], sm_scale, dq[a:b], dk[a:b], dv[a:b])
    if hk_segs and hk_stats["checks"] < HK_CHECK:
        # Diagnostic (FASTATTN_HK_CHECK=n): both backends on the first n real calls, differences printed.
        hk_stats["checks"] += 1
        o2, l2 = attn_forward(q, k, v, sm_scale, bounds=bounds, backend="triton")
        ref = attn_backward(do, q, k, v, o2, l2, sm_scale, bounds=bounds, backend="triton")
        a, b = hk_segs[0]
        rel = lambda x, y: ((x[a:b].float() - y[a:b].float()).norm() / y[a:b].float().norm()).item()
        r1 = b - a
        r0 = max(0, r1 - 2048)
        ref_o, ref_dq = _dense_rows(q[a:b], k[a:b], v[a:b], do[a:b], sm_scale, r0, r1)
        err = lambda x, y: ((x[a + r0:b].float() - y).norm() / y.norm()).item()
        line = (f"[fastattn] hipkittens vs triton, pid {os.getpid()}, {b - a}-token document: rel diff out {rel(out, o2):.2e} "
                f"dq {rel(dq, ref[0]):.2e} dk {rel(dk, ref[1]):.2e} dv {rel(dv, ref[2]):.2e}; lse std {l2[a:b].std().item() / LOG2E:.2f} nats, "
                f"max - mean {(l2[a:b].max() - l2[a:b].mean()).item() / LOG2E:.2f}; vs fp32 dense on the last {r1 - r0} rows: "
                f"hk out {err(out, ref_o):.2e} dq {err(dq, ref_dq):.2e} triton out {err(o2, ref_o):.2e} dq {err(ref[0], ref_dq):.2e}")
        path = os.environ.get("FASTATTN_HK_CHECK_FILE")
        if path:
            with open(path, "a") as f:
                f.write(line + "\n")
        else:
            print(line, flush=True)
    return dq, dk, dv


def _bounds(cu_seqlens, total: int):
    if cu_seqlens is None:
        return [0, total]
    return cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else list(cu_seqlens)


def varlen_forward(q, k, v, cu_seqlens, sm_scale: float):
    """attn_forward for documents packed along dim 0 (cu_seqlens as in flash-attn). Returns (out, lse2)."""
    bounds = _bounds(cu_seqlens, q.shape[0])
    out, lse = attn_forward(q, k, v, sm_scale, bounds=bounds)
    if bounds[-1] < q.shape[0]:  # padding after the last document
        out[bounds[-1]:] = 0
        lse[bounds[-1]:] = 0
    return out, lse


def varlen_backward(do, q, k, v, out, lse, cu_seqlens, sm_scale: float, dq=None, dk=None, dv=None):
    """attn_backward for documents packed along dim 0. Returns (dq, dk, dv); fills dq/dk/dv when given."""
    bounds = _bounds(cu_seqlens, q.shape[0])
    dq, dk, dv = attn_backward(do.contiguous(), q, k, v, out, lse, sm_scale, dq=dq, dk=dk, dv=dv, bounds=bounds)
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
