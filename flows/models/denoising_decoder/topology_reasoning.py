# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# Topology-Guided Attention Module
# Inspired by BeTop (NeurIPS'24): "Reasoning Multi-Agent Behavioral Topology
# for Interactive Autonomous Driving" by Haochen Liu et al.
#
# Key idea: Instead of attending to ALL scene agents uniformly, predict per-query
# interaction topology and focus attention on the most relevant agents.

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopologyReasoningHead(nn.Module):
    """Scores how much each agent matters to each mode query and keeps the top-K agents.

    Each decoder layer has its own projections:
    score = gate * <q_proj(query), k_proj(agent)> / sqrt(D_topo)
    """
    
    def __init__(self, d_query, d_obj, num_decoder_layers, top_k=16, d_topo=128, dropout=0.1):
        super().__init__()
        
        self.d_query = d_query
        self.d_obj = d_obj
        self.d_topo = d_topo
        self.top_k = top_k
        self.num_decoder_layers = num_decoder_layers
        
        # One set of projections per layer
        self.q_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_query, d_topo),
                nn.ReLU(),
                nn.Linear(d_topo, d_topo),
            ) for _ in range(num_decoder_layers)
        ])
        
        self.k_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_obj, d_topo),
                nn.ReLU(),
                nn.Linear(d_topo, d_topo),
            ) for _ in range(num_decoder_layers)
        ])
        
        # One gate per layer, starting near zero
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_query, 1),
                nn.Sigmoid()
            ) for _ in range(num_decoder_layers)
        ])
        
        # Initialize gate bias to negative value so initial gate ≈ 0 (permissive)
        for gate in self.gates:
            nn.init.constant_(gate[0].bias, -2.0)
        
        self.dropout = nn.Dropout(dropout)
    
    def compute_topology(self, query_content, center_objects_feature, obj_feature, obj_mask, layer_idx):
        """Select the top-K agents per query.

        query_content, center_objects_feature [B, K, D_query]; obj_feature [B, N, D_obj]; obj_mask [B, N].
        Returns topo_logits [B, K, N] and topo_indexing [B, K, top_k].
        """
        B, K, _ = query_content.shape
        N = obj_feature.shape[1]
        
        # Combine query content with ego context for robust topology even at layer 0
        combined_query = query_content + center_objects_feature  # [B, K, D_query]
        
        # Project to topology space
        q = self.q_projs[layer_idx](combined_query)   # [B, K, D_topo]
        k = self.k_projs[layer_idx](obj_feature)       # [B, N, D_topo]
        
        q = self.dropout(q)
        k = self.dropout(k)
        
        # Bilinear interaction scoring (scaled dot-product)
        topo_logits = torch.bmm(q, k.transpose(1, 2)) / (self.d_topo ** 0.5)  # [B, K, N]
        
        # Compute gate value (how much to trust topology vs attend-to-all)
        gate = self.gates[layer_idx](combined_query)  # [B, K, 1]
        
        # Apply the gate
        topo_logits = topo_logits * gate  # [B, K, N]
        
        # Ensure obj_mask is bool for correct bitwise operations
        obj_mask_bool = obj_mask.bool() if obj_mask.dtype != torch.bool else obj_mask
        
        # Rank invalid agents last; -inf would give NaN in the BCE loss
        topo_logits = topo_logits.masked_fill(~obj_mask_bool[:, None, :], -1e9)
        
        # One-time diagnostic to verify mask correctness
        if not hasattr(self, '_topo_diag_done'):
            self._topo_diag_done = True
            num_valid = obj_mask_bool.sum(dim=-1)  # [B]
            valid_logit_mask = obj_mask_bool[:, None, :].expand_as(topo_logits)
            has_nan = topo_logits[valid_logit_mask].isnan().any().item()
            has_inf = topo_logits[valid_logit_mask].isinf().any().item()
            all_inf_rows = (topo_logits <= -1e8).all(dim=-1).any().item()  # any query with ALL masked out?
            print(f"TOPO DIAG L{layer_idx}: obj_mask.dtype={obj_mask.dtype}, "
                  f"num_valid=[{num_valid.min().item()}, {num_valid.max().item()}], "
                  f"gate_mean={gate.mean().item():.4f}, "
                  f"valid_logits_nan={has_nan}, valid_logits_inf={has_inf}, "
                  f"all_inf_rows={all_inf_rows}, N={N}, top_k={self.top_k}", flush=True)
        
        # Select top-K agents per query
        effective_k = min(self.top_k, N)
        
        # Clamp effective_k to number of valid agents per batch element
        num_valid = obj_mask_bool.sum(dim=-1)  # [B]
        min_valid = num_valid.min().item()
        
        # If some batch elements have fewer valid agents than top_k, reduce effective_k
        if min_valid < effective_k:
            effective_k = max(1, min_valid)
        
        _, topo_indexing = topo_logits.topk(effective_k, dim=-1)  # [B, K, effective_k]
        
        # All selected agents should be valid
        selected_validity = torch.gather(
            obj_mask_bool[:, None, :].expand(-1, K, -1), 2, topo_indexing
        )  # [B, K, effective_k]
        
        # Fix any invalid selections by replacing with first valid agent index
        if not selected_validity.all():
            first_valid = obj_mask_bool.float().argmax(dim=-1)  # [B]
            topo_indexing = topo_indexing.clone()
            topo_indexing[~selected_validity] = first_valid[:, None, None].expand_as(topo_indexing)[~selected_validity]
        
        return topo_logits, topo_indexing
    
    @staticmethod
    def compute_gt_topology(center_gt_trajs, center_gt_trajs_mask,
                            obj_trajs_future_state, obj_trajs_future_mask,
                            obj_mask, distance_threshold=5.0):
        """Label agent j as interacting if its future comes within distance_threshold meters of the center agent.

        Returns [B, N] with 1 for interacting and 0 otherwise.
        """
        B, T, _ = center_gt_trajs.shape
        N = obj_trajs_future_state.shape[1]
        
        # Center agent positions: [B, 1, T, 2]
        center_pos = center_gt_trajs[:, :, 0:2].unsqueeze(1)
        
        # All agents' positions: [B, N, T, 2]
        agents_pos = obj_trajs_future_state[:, :, :, 0:2]
        
        # Pairwise distances at each timestep: [B, N, T]
        dist = (center_pos - agents_pos).norm(dim=-1)
        
        # Mask out invalid timesteps (set distance to inf so they don't count)
        valid_mask = center_gt_trajs_mask[:, None, :].bool() & obj_trajs_future_mask.bool()  # [B, N, T]
        dist = dist.masked_fill(~valid_mask, float('inf'))
        
        # Minimum distance over the future horizon: [B, N]
        min_dist = dist.min(dim=-1).values
        
        # Binary interaction label: agents within threshold are "interacting"
        gt_topo = (min_dist < distance_threshold).float()
        
        # Mask out invalid objects
        gt_topo = gt_topo * obj_mask.float()
        
        return gt_topo
    
    @staticmethod
    def compute_topology_loss(topo_logits, gt_topo, obj_mask, center_gt_positive_idx):
        """BCE loss on the interaction scores of the mode that matches the ground truth."""
        B, K, N = topo_logits.shape
        
        # Select the positive mode's topology prediction: [B, N]
        pos_topo_logits = topo_logits[torch.arange(B, device=topo_logits.device), center_gt_positive_idx]
        
        # Only valid agents count
        valid = obj_mask.bool()  # [B, N]
        
        # Invalid positions are masked out below
        safe_logits = torch.where(valid, pos_topo_logits, torch.zeros_like(pos_topo_logits))
        safe_targets = torch.where(valid, gt_topo, torch.zeros_like(gt_topo))
        
        # Compute BCE on all positions
        loss = F.binary_cross_entropy_with_logits(
            safe_logits, safe_targets, reduction='none'
        )  # [B, N]
        
        # Zero out invalid positions and average over valid ones per sample
        valid_count = valid.float().sum(dim=-1).clamp_min(1.0)  # [B]
        loss = (loss * valid.float()).sum(dim=-1) / valid_count  # [B]
        
        return loss
