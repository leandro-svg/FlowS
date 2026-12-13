# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import torch
import torch.nn as nn


class SceneAgentAttention(nn.Module):
    """Self-attention between agents of the same scene, applied per mode."""

    MAX_REAL_AGENTS_PER_SCENE = 16

    def __init__(self, d_model: int, nhead: int, num_decoder_layers: int,
                 dropout: float = 0.1, ff_mult: int = 4):
        super().__init__()
        base = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.layers = nn.ModuleList([copy.deepcopy(base) for _ in range(num_decoder_layers)])
        self.d_model = d_model
        self.num_decoder_layers = num_decoder_layers

        # Zero-init so the block starts as identity
        for layer in self.layers:
            nn.init.zeros_(layer.linear2.weight)
            nn.init.zeros_(layer.linear2.bias)

    @staticmethod
    def _build_scene_layout(B: int, batch_sample_count, device):
        if batch_sample_count is None:
            return None, 1, 1
        S = len(batch_sample_count)
        if S == 0 or sum(batch_sample_count) != B:
            return None, 1, 1
        if max(batch_sample_count) > SceneAgentAttention.MAX_REAL_AGENTS_PER_SCENE:
            return None, 1, 1
        scene_idx = torch.empty(B, dtype=torch.long, device=device)
        start = 0
        a_max = 0
        for s, n in enumerate(batch_sample_count):
            if n > 0:
                scene_idx[start:start + n] = s
                if n > a_max:
                    a_max = n
            start += n
        return scene_idx, max(a_max, 1), S

    def forward(self, query_content: torch.Tensor, batch_sample_count, layer_idx: int):
        B, K, D = query_content.shape
        if batch_sample_count is None:
            return query_content

        scene_idx, a_max, S = self._build_scene_layout(B, batch_sample_count, query_content.device)
        if scene_idx is None or a_max <= 1:
            return query_content

        padded = query_content.new_zeros(S, a_max, K, D)
        valid = torch.zeros(S, a_max, dtype=torch.bool, device=query_content.device)
        start = 0
        for s, n in enumerate(batch_sample_count):
            if n > 0:
                padded[s, :n] = query_content[start:start + n]
                valid[s, :n] = True
            start += n

        padded = padded.permute(0, 2, 1, 3).contiguous()
        flat = padded.view(S * K, a_max, D)
        key_pad = (~valid).unsqueeze(1).expand(-1, K, -1).reshape(S * K, a_max)

        out = self.layers[layer_idx](flat, src_key_padding_mask=key_pad)
        out = out.view(S, K, a_max, D).permute(0, 2, 1, 3).contiguous()

        result = query_content.clone()
        start = 0
        for s, n in enumerate(batch_sample_count):
            if n > 0:
                result[start:start + n] = out[s, :n]
            start += n
        return result
