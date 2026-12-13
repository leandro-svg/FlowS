# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Use only K' of the K anchors at inference (ANCHOR_EVAL_TOPK=K').

The anchors are chosen per agent type by farthest point sampling, and the prior and the decoder
use the same ones. Without the variable nothing changes. See runner/scripts/sweep_anchors.sh.
"""

import os
from typing import Dict

import torch

# Module-level cache: (object_type_key, k, num_points) -> cpu LongTensor [k]
_SUBSET_CACHE: Dict[tuple, torch.Tensor] = {}


def anchor_eval_topk() -> int:
    """Parse ANCHOR_EVAL_TOPK env toggle. Returns 0 when unset/invalid (= OFF)."""
    raw = os.environ.get('ANCHOR_EVAL_TOPK', '0')
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return 0
    return val if val > 0 else 0


def fps_indices(points: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic farthest point sampling: k indices out of points [N, 2]."""
    pts = points.detach().to('cpu', torch.float64).reshape(-1, 2)
    n = pts.shape[0]
    if k >= n:
        return torch.arange(n, dtype=torch.long)

    # Deterministic start: the point closest to the centroid.
    centroid = pts.mean(dim=0, keepdim=True)
    start = torch.argmin((pts - centroid).norm(dim=-1)).item()

    selected = torch.empty(k, dtype=torch.long)
    selected[0] = start
    # min distance from every point to the selected set
    min_dist = (pts - pts[start:start + 1]).norm(dim=-1)
    for i in range(1, k):
        nxt = torch.argmax(min_dist).item()  # stable tie-break: first max
        selected[i] = nxt
        min_dist = torch.minimum(min_dist, (pts - pts[nxt:nxt + 1]).norm(dim=-1))

    # Keep the original mode order
    return torch.sort(selected).values


def per_type_indices(intention_points_dict: Dict, k: int) -> Dict:
    """FPS subset per object type over that type's intention points. Cached."""
    out = {}
    for obj_type, pts in intention_points_dict.items():
        key = (obj_type, int(k), int(pts.reshape(-1, 2).shape[0]))
        if key not in _SUBSET_CACHE:
            _SUBSET_CACHE[key] = fps_indices(pts, k)
        out[obj_type] = _SUBSET_CACHE[key]
    return out


def per_sample_indices(intention_points_dict: Dict, center_objects_type, k: int,
                       device) -> torch.Tensor:
    """Selected mode indices per sample, [B, k]. Agents of the same type share the same modes."""
    type_idx = per_type_indices(intention_points_dict, k)
    rows = [type_idx[center_objects_type[i]] for i in range(len(center_objects_type))]
    return torch.stack(rows, dim=0).to(device)


def gather_modes(tensor: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Select modes: tensor [B, K, ...] and indices [B, K'] -> [B, K', ...]."""
    if tensor is None:
        return None
    expand_shape = [-1, -1] + list(tensor.shape[2:])
    view_shape = list(idx.shape) + [1] * (tensor.dim() - 2)
    idx_exp = idx.view(view_shape).expand(expand_shape)
    return torch.gather(tensor, 1, idx_exp)
