"""PyTorch version of the compiled attention operators, with the same inputs and outputs.

Used when MTR_ATTN_PURE_PYTHON=1. The compiled ones give NaN gradients on H100/H200.
"""

from __future__ import annotations

import torch


def _key_offsets(key_batch_cnt: torch.Tensor) -> torch.Tensor:
    """Cumulative offset of each batch's first key in the flat key tensor."""
    if key_batch_cnt.numel() == 0:
        return key_batch_cnt
    return torch.cat([
        torch.zeros(1, dtype=key_batch_cnt.dtype, device=key_batch_cnt.device),
        torch.cumsum(key_batch_cnt[:-1], dim=0),
    ])


def attention_weight_computation(
    query_batch_cnt: torch.Tensor,    # [B] int — unused (consistency with CUDA API)
    key_batch_cnt: torch.Tensor,      # [B] int — keys per batch
    index_pair_batch: torch.Tensor,   # [N] int — batch index of each query
    index_pair: torch.Tensor,         # [N, L] int — per-batch-relative key indices, -1 = padding
    query_features: torch.Tensor,     # [N, H, D] float
    key_features: torch.Tensor,       # [M, H, D] float
) -> torch.Tensor:
    """Attention logits [N, L, H].

    Padding entries (index -1) are zero, as in the CUDA version. Queries are processed in chunks to save memory.
    """
    N, L = index_pair.shape
    H = query_features.shape[1]
    D = query_features.shape[2]
    M = key_features.shape[0]

    key_offset = _key_offsets(key_batch_cnt)            # [B]
    q_key_offset = key_offset[index_pair_batch]          # [N]
    abs_index_raw = index_pair + q_key_offset.unsqueeze(-1)  # [N, L]
    pad_mask = index_pair < 0                            # [N, L] — True where padding
    abs_index = abs_index_raw.clamp(min=0, max=M - 1)    # [N, L]

    # Chunked compute. Choose chunk so peak gathered tensor stays bounded.
    fp_bytes = query_features.element_size()
    target_peak = 256 * 1024 * 1024
    chunk = max(1, int(target_peak // (max(L * H * D, 1) * fp_bytes)))
    if chunk >= N:
        k_gathered = key_features[abs_index]                                    # [N, L, H, D]
        out = torch.einsum('nhd,nlhd->nlh', query_features, k_gathered)
        # Zero out padding entries (matches CUDA op's pre-zeroed buffer).
        return out.masked_fill(pad_mask.unsqueeze(-1), 0.0)

    out_chunks = []
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        k_g = key_features[abs_index[s:e]]                                       # [chunk, L, H, D]
        chunk_out = torch.einsum('nhd,nlhd->nlh', query_features[s:e], k_g)
        chunk_out = chunk_out.masked_fill(pad_mask[s:e].unsqueeze(-1), 0.0)
        out_chunks.append(chunk_out)
    return torch.cat(out_chunks, dim=0)


def attention_value_computation(
    query_batch_cnt: torch.Tensor,    # [B] int — unused
    key_batch_cnt: torch.Tensor,      # [B] int
    index_pair_batch: torch.Tensor,   # [N] int
    index_pair: torch.Tensor,         # [N, L] int
    attn_weight: torch.Tensor,        # [N, L, H] float (post-softmax)
    value_features: torch.Tensor,     # [M, H, V] float
) -> torch.Tensor:
    """Weighted sum of the values, [N, H, V]. Padding entries must have zero weight."""
    N, L, H = attn_weight.shape
    M, _, V = value_features.shape

    key_offset = _key_offsets(key_batch_cnt)
    q_key_offset = key_offset[index_pair_batch]
    abs_index = index_pair + q_key_offset.unsqueeze(-1)
    abs_index = abs_index.clamp(min=0, max=M - 1)

    fp_bytes = value_features.element_size()
    target_peak = 256 * 1024 * 1024
    chunk = max(1, int(target_peak // (max(L * H * V, 1) * fp_bytes)))
    if chunk >= N:
        v_gathered = value_features[abs_index]                          # [N, L, H, V]
        return torch.einsum('nlh,nlhv->nhv', attn_weight, v_gathered)

    out_chunks = []
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        v_g = value_features[abs_index[s:e]]                            # [chunk, L, H, V]
        out_chunks.append(torch.einsum('nlh,nlhv->nhv', attn_weight[s:e], v_g))
    return torch.cat(out_chunks, dim=0)


# v1 and v2 compute the same thing
class _Module:
    attention_weight_computation = staticmethod(attention_weight_computation)
    attention_value_computation = staticmethod(attention_value_computation)


v1 = _Module()
v2 = _Module()
