"""Run Transformer Engine's FlashAttention calls on PyTorch's SDPA kernel on ROCm.

The backward of AMD's flash-attn port is slow at head dim 256. One causal 49,152-token sequence with Qwen3.5-4B's
attention shape (16 query heads, 4 KV heads) on an MI355X: 253 ms, against 185 ms for PyTorch's memory-efficient
SDPA (AOTriton). Outputs and gradients agree to 0.2% (relative L2, bf16).
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from skyrl.backends.skyrl_train.gpu_platform import is_rocm


def _causal_sdpa(q, k, v, cu_seqlens, scale):
    """Causal attention of packed ``[tokens, heads, head_dim]`` inputs, one sequence at a time."""
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k, v = (x.repeat_interleave(groups, dim=1) for x in (k, v))
    lengths = cu_seqlens.diff().tolist()
    out = []
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for parts in zip(*(x.split(lengths) for x in (q, k, v))):
            qkv = [x.transpose(0, 1)[None] for x in parts]
            attn = torch.nn.functional.scaled_dot_product_attention(*qkv, is_causal=True, scale=scale)
            out.append(attn[0].transpose(0, 1))
    return torch.cat(out).contiguous()


def use_sdpa_for_flash_attn_on_rocm() -> None:
    """Replace TE's varlen FlashAttention function. Does nothing off ROCm.

    Calls it does not cover (not causal, dropout, a limited window, ALiBi, KV cache) still use flash-attn.
    """
    if not is_rocm():
        return
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    flash_attn = backends.flash_attn_varlen_func
    if flash_attn is None or getattr(flash_attn, "_skyrl_sdpa", False):
        return

    def varlen(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        plain = kwargs.get("alibi_slopes") is None and kwargs.get("block_table") is None
        full_window = tuple(kwargs.get("window_size") or (-1, -1)) in ((-1, -1), (-1, 0))
        if causal and not dropout_p and plain and full_window and q.shape[0] == k.shape[0] == int(cu_q[-1]):
            return _causal_sdpa(q, k, v, cu_q, softmax_scale)
        return flash_attn(
            q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, softmax_scale=softmax_scale, causal=causal, **kwargs
        )

    varlen._skyrl_sdpa = True
    backends.flash_attn_varlen_func = varlen
