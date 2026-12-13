# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Learned prior of FlowS.

Maps the scene context [B, D] to K anchor trajectories per agent: means [B, K, T, 2],
per-timestep standard deviations [B, K, T] and mixture weights [B, K].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict


class PixelShuffle1D(nn.Module):
    def __init__(self, upscale_factor: int = 2):
        super().__init__()
        self.r = upscale_factor
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L] with C % r == 0 → [B, C/r, L*r]
        B, C, L = x.shape
        r = self.r
        assert C % r == 0, f"Channels {C} not divisible by upscale {r}"
        x = x.view(B, C // r, r, L)           # [B, C/r, r, L]
        x = x.permute(0, 1, 3, 2).contiguous()# [B, C/r, L, r]
        x = x.view(B, C // r, L * r)          # [B, C/r, L*r]
        return x


class TemporalUpsample(nn.Module):
    def __init__(self, groups=8):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv1d(2, 64, 5, padding=2),
            nn.GroupNorm(groups if 64 % groups == 0 else 8, 64),
            nn.SiLU(),
            PixelShuffle1D(2),                   # 32 @ T/2
        )
        self.refine_half = nn.Sequential(
            nn.Conv1d(32, 32, 5, padding=2),
            nn.GroupNorm(groups if 32 % groups == 0 else 4, 32),
            nn.SiLU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv1d(32, 96, 5, padding=2),
            nn.GroupNorm(groups if 96 % groups == 0 else 8, 96),
            nn.SiLU(),
            PixelShuffle1D(2),                   # 48 @ T
        )
        self.head = nn.Sequential(
            nn.Conv1d(48, 16, 3, padding=1),
            nn.GroupNorm(groups if 16 % groups == 0 else 4, 16),
            nn.SiLU(),
            nn.Conv1d(16, 2, 3, padding=1),
        )
        # Unused in forward(); kept so the released checkpoints keep the same keys
        self.skip_proj = nn.Conv1d(2, 2, 1)

    def forward(self, coarse_xy):                # [B*K, 2, T/4]
        x = self.stage1(coarse_xy)
        x = self.refine_half(x)
        x = self.stage2(x)
        out = self.head(x)                       # [B*K, 2, T]
        return out

class EnhancedConditionalPriorNetwork(nn.Module):
    """Scene-conditioned prior over K trajectory modes.

    Args:
        context_dim: size of the context features
        num_query: number of modes K
        num_future_frames: trajectory length T
        init_sigma: initial bias of log sigma
        mixture_temp: softmax temperature of the mixture weights (> 1 is softer)
    """
    
    def __init__(
        self,
        context_dim: int = 256,
        num_query: int = 64,
        num_future_frames: int = 80,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.10,
        init_sigma: float = -0.5,
        use_mode_embeddings: bool = True,
        use_per_timestep_sigma: bool = True,
        use_mixture_weights: bool = True,
        mixture_temp: float = 1.0,
    ):
        super().__init__()
        
        self.context_dim = context_dim
        self.num_query = num_query
        self.num_future_frames = num_future_frames
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_mode_embeddings = use_mode_embeddings
        self.use_per_timestep_sigma = use_per_timestep_sigma
        self.use_mixture_weights = use_mixture_weights
        self.mixture_temp = mixture_temp

        # One learned query per mode
        if use_mode_embeddings:
            # Learned embeddings per mode (encourages specialization)
            self.mode_queries = nn.Embedding(num_query, hidden_dim)
            nn.init.normal_(self.mode_queries.weight, std=0.01)
        
        # Context encoder: projection followed by residual blocks
        self.context_projection = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # Residual blocks for depth
        self.residual_blocks = nn.ModuleList()
        for i in range(num_layers - 1):
            block = nn.ModuleDict({
                'linear1': nn.Linear(hidden_dim, hidden_dim * 2),
                'norm1': nn.LayerNorm(hidden_dim * 2),
                'linear2': nn.Linear(hidden_dim * 2, hidden_dim),
                'norm2': nn.LayerNorm(hidden_dim),
                'dropout': nn.Dropout(dropout),
            })
            self.residual_blocks.append(block)
        
        # Mode conditioning
        if use_mode_embeddings:
            # FiLM: scale and shift the context features per mode
            self.film_gamma = nn.Linear(hidden_dim, hidden_dim)
            self.film_beta = nn.Linear(hidden_dim, hidden_dim)
        
        # Trajectory head: predicts T/4 waypoints, then upsamples to T
        self.waypoint_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_future_frames // 4 * 2),  # T/4 waypoints (x,y)
        )

        self.temporal_upsample = TemporalUpsample()  # outputs [B*K, 2, T]

        # Uncertainty head
        if use_per_timestep_sigma:
            # Deeper per-timestep σ[t] for time-varying uncertainty
            self.sigma_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_future_frames),  # [B, K, T]
            )
        else:
            # Deeper scalar σ per mode
            self.sigma_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.LayerNorm(hidden_dim // 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 4, 1),  # [B, K, 1]
            )
        
        # Mixture weight head
        if use_mixture_weights:
            self.mixture_weight_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.LayerNorm(hidden_dim // 4),
                nn.ReLU(),
                nn.Linear(hidden_dim // 4, 1),  # [B, K, 1] → softmax to get π_k
            )
        
        # Initial sigma
        if use_per_timestep_sigma:
            # Start with uncertainty that grows over time
            with torch.no_grad():
                # Create on correct device (handle both CPU and CUDA initialization)
                device = self.sigma_head[-1].bias.device
                time_schedule = torch.linspace(init_sigma, init_sigma + 1.0, num_future_frames, device=device)
                self.sigma_head[-1].bias.copy_(time_schedule)
        else:
            nn.init.constant_(self.sigma_head[-1].bias, init_sigma)
        
        # Log the network size
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[PriorNetworkV2] Initialized with {trainable_params:,} trainable parameters "
              f"(hidden_dim={hidden_dim}, num_layers={num_layers})")
        print(f"[PriorNetworkV2] Architecture: "
              f"context_dim={context_dim} → hidden_dim={hidden_dim} → "
              f"mu[{num_query}x{num_future_frames}x2], sigma[{num_query}x{'T' if use_per_timestep_sigma else '1'}]")

    def forward(
        self, 
        context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Predict the prior from context features [B, D].

        Returns mu [B, K, T, 2], log_sigma [B, K, T] or [B, K, 1], and mixture_weights [B, K] or None.
        """
        
        B = context.shape[0]
        device = context.device
        
        # Guard against NaNs in the context
        context = torch.nan_to_num(context, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # Encode the context
        context_latent = self.context_projection(context)  # [B, hidden_dim]
        
        # Apply residual blocks
        for block in self.residual_blocks:
            # Residual connection: h_new = h_old + MLP(h_old)
            residual = context_latent
            h = torch.relu(block['norm1'](block['linear1'](context_latent)))
            h = block['dropout'](h)
            h = block['norm2'](block['linear2'](h))
            context_latent = residual + h  # [B, hidden_dim]

        # Condition on the mode
        if self.use_mode_embeddings:
            # Get mode queries
            mode_queries = self.mode_queries.weight  # [K, hidden_dim]
            
            # Apply FiLM: modulate context with mode-specific γ, β
            gamma = self.film_gamma(mode_queries)  # [K, hidden_dim]
            beta = self.film_beta(mode_queries)    # [K, hidden_dim]
            
            # Broadcast context and modulate: [B, 1, D] ⊙ [1, K, D] + [1, K, D]
            context_expanded = context_latent.unsqueeze(1)  # [B, 1, hidden_dim]
            gamma_expanded = gamma.unsqueeze(0)  # [1, K, hidden_dim]
            beta_expanded = beta.unsqueeze(0)    # [1, K, hidden_dim]
            
            mode_latents = gamma_expanded * context_expanded + beta_expanded  # [B, K, hidden_dim]
        else:
            # Simple repeat (no mode specialization)
            mode_latents = context_latent.unsqueeze(1).repeat(1, self.num_query, 1)  # [B, K, hidden_dim]
        
        # Guard against NaNs after FiLM
        mode_latents = torch.nan_to_num(mode_latents, nan=0.0, posinf=1e6, neginf=-1e6)
        mode_latents = torch.clamp(mode_latents, min=-1e6, max=1e6)
        
        # Means
        
        waypoints = self.waypoint_predictor(mode_latents)  # [B, K, (T/4)*2]
        
        B, K, _ = waypoints.shape
        waypoints = waypoints.reshape(B * K, self.num_future_frames // 4, 2)  # [B*K, T/4, 2]
        waypoints = waypoints.permute(0, 2, 1)                     # [B*K, 2, T/4]

        mu_flat = self.temporal_upsample(waypoints)                # [B*K, 2, T]
        mu_flat = mu_flat.permute(0, 2, 1)                         # [B*K, T, 2]
        mu = mu_flat.reshape(B, K, self.num_future_frames, 2)      # [B, K, T, 2]

        # Bound the means
        mu = torch.nan_to_num(mu, nan=0.0, posinf=200.0, neginf=-200.0)
        mu = torch.clamp(mu, min=-200.0, max=200.0)
        
        # Standard deviations
        log_sigma = self.sigma_head(mode_latents)  # [B, K, T] or [B, K, 1]
        
        # Bound log sigma
        log_sigma = torch.nan_to_num(log_sigma, nan=0.0, posinf=2.0, neginf=-10.0)
        
        # Clamp for stability (softplus alternative: log(ε + softplus(h)))
        if self.use_per_timestep_sigma:
            log_sigma = torch.clamp(log_sigma, min=-10.0, max=2.0)  # [B, K, T]
        else:
            log_sigma = torch.clamp(log_sigma, min=-10.0, max=2.0)  # [B, K, 1]
            log_sigma = log_sigma.squeeze(-1)  # [B, K]
        
        # Mixture weights
        mixture_weights = None
        if self.use_mixture_weights:
            logits = self.mixture_weight_head(mode_latents).squeeze(-1)  # [B, K]
            # Bound the logits
            logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
            logits = torch.clamp(logits, min=-10.0, max=10.0)
            # Apply temperature scaling: higher temp = more uniform distribution
            mixture_weights = F.softmax(logits / self.mixture_temp, dim=-1)  # [B, K]
            # Guard against all-inf case producing NaN from softmax
            mixture_weights = torch.nan_to_num(mixture_weights, nan=1.0/self.num_query)
        
        return mu, log_sigma, mixture_weights
    
    def sample(
        self,
        context: torch.Tensor,
        epsilon: Optional[torch.Tensor] = None,
        detach_prior: bool = False,
        tau: float = 1.0,
        sigma_min: Optional[float] = None,
        sigma_max: Optional[float] = None,
        anisotropic_noise: Optional[Tuple[float, float]] = (0.4, 0.2),  # (x, y) noise scale
        smooth_noise_kernel: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Sample anchors Y_0 = mu + tau * sigma * epsilon.

        Args:
            context: [B, D] context features
            epsilon: optional noise [B, K, T, 2]
            detach_prior: block CFM gradients into the prior
            tau: sampling temperature (> 1 is more diverse)
            sigma_min, sigma_max: optional bounds on sigma

        Returns Y_0, mu, sigma, epsilon, mixture_weights.
        """
        B = context.shape[0]
        device = context.device
        
        # Get distribution parameters
        mu, log_sigma, mixture_weights = self.forward(context)
        sigma = torch.exp(log_sigma)
        
        # Bound sigma
        sigma = torch.nan_to_num(sigma, nan=1.0, posinf=7.0, neginf=1e-4)
        
        # Apply sigma constraints to prevent collapse AND explosion
        if sigma_min is not None and sigma_min > 0:
            sigma = sigma.clamp_min(sigma_min)
        if sigma_max is not None and sigma_max > 0:
            sigma = sigma.clamp_max(sigma_max)
        
        # Sample noise
        if epsilon is None:
            epsilon = torch.randn(B, self.num_query, self.num_future_frames, 2, device=device)
        else:
            # Ensure finite
            epsilon = torch.nan_to_num(epsilon, nan=0.0)

        # Optionally smooth noise over time for coherent lateral variations
        if smooth_noise_kernel and smooth_noise_kernel > 1:
            k = int(smooth_noise_kernel)
            pad = k // 2
            # reshape to [B*K*2, 1, T] for avg_pool1d
            ek = epsilon.permute(0,1,3,2).reshape(B * self.num_query * 2, 1, self.num_future_frames)
            ek = F.avg_pool1d(F.pad(ek, (pad, pad), mode="replicate"), kernel_size=k, stride=1)
            epsilon = ek.reshape(B, self.num_query, 2, self.num_future_frames).permute(0,1,3,2)

        # Optional extra lateral noise at inference
        if anisotropic_noise is not None:
            sx, sy = anisotropic_noise
            # Avoid NaNs/infs in scaling
            sx = float(sx) if sx is not None else 1.0
            sy = float(sy) if sy is not None else 1.0
            scale = torch.tensor([sx, sy], device=device, dtype=epsilon.dtype).view(1,1,1,2)
            epsilon = epsilon * scale
        
        # Reparameterization trick with temperature: Y_0 = μ + (τ·σ)·ε
        if self.use_per_timestep_sigma:
            # σ is per-timestep: [B, K, T] → [B, K, T, 1]
            sigma_expanded = sigma.unsqueeze(-1)  # [B, K, T, 1]
        else:
            # σ is scalar per mode: [B, K] → [B, K, 1, 1]
            sigma_expanded = sigma.unsqueeze(-1).unsqueeze(-1)  # [B, K, 1, 1]
        
        # Apply temperature scaling to sigma
        Y_0 = mu + (tau * sigma_expanded) * epsilon  # [B, K, T, 2]
        
        # Guard the final samples
        Y_0 = torch.nan_to_num(Y_0, nan=0.0, posinf=200.0, neginf=-200.0)
        Y_0 = torch.clamp(Y_0, min=-200.0, max=200.0)
        
        # Block CFM gradients: the prior then trains only on its own losses
        if detach_prior:
            Y_0 = Y_0.detach()
        
        return Y_0, mu, sigma, epsilon, mixture_weights
    
    def compute_nll_loss(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        gt_traj: torch.Tensor,
        mixture_weights: Optional[torch.Tensor] = None,
        train_mixture_weights: bool = True,
        mixture_loss_weight: float = 0.05,
        mixture_temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Negative log-likelihood of the ground truth, plus optional supervision of the mixture weights.

        mu [B, K, T, 2], sigma [B, K, T] or [B, K], gt_traj [B, T, 2], mixture_weights [B, K] or None.
        Returns the scalar loss and a dictionary of statistics.
        """
        B, K, T, D = mu.shape
        
        # Expand GT
        gt_expanded = gt_traj.unsqueeze(1)  # [B, 1, T, 2]
        
        # Squared error
        diff = gt_expanded - mu  # [B, K, T, 2]
        squared_error = diff ** 2  # [B, K, T, 2]
        
        # Expand sigma
        if self.use_per_timestep_sigma:
            sigma_expanded = sigma.unsqueeze(-1)  # [B, K, T, 1]
        else:
            sigma_expanded = sigma.unsqueeze(-1).unsqueeze(-1)  # [B, K, 1, 1]
        
        # NLL per mode (without constant term for optimization)
        nll_per_mode = 0.5 * torch.sum(
            squared_error / (sigma_expanded ** 2 + 1e-6) + 2 * torch.log(sigma_expanded + 1e-6),
            dim=[2, 3]
        )  # [B, K]
        
        # Include the constant so the loss stays non-negative
        import math
        nll_constant = 0.5 * (T * D) * math.log(2 * math.pi)  # ≈ 147.0 for T=80, D=2
        nll_full_per_mode = nll_per_mode + nll_constant  # [B, K], always positive
        
        # Min-over-modes (use full NLL for optimization)
        nll_best_mode, best_mode_idx = nll_full_per_mode.min(dim=1)  # [B]
        loss_nll = nll_best_mode.mean()
        
        # For backward compatibility: also compute NLL without constant for diagnostics
        nll_best_mode_no_const = nll_per_mode.min(dim=1)[0].mean()
        
        # Optional: Train mixture weights to align with per-mode NLL responsibilities
        loss_mixture = torch.tensor(0.0, device=mu.device)
        if train_mixture_weights and mixture_weights is not None:
            # Compute soft responsibilities from NLL (lower NLL = higher responsibility)
            with torch.no_grad():
                responsibilities = torch.softmax(-nll_per_mode / mixture_temperature, dim=-1)  # [B, K]
            
            # KL(q || pi), with q the responsibilities
            loss_mixture = torch.sum(
                responsibilities * (torch.log(responsibilities + 1e-8) - torch.log(mixture_weights + 1e-8)),
                dim=-1
            ).mean()
            
            loss_mixture = mixture_loss_weight * loss_mixture
        
        # Total loss
        total_loss = loss_nll + loss_mixture
        
        # Diagnostics
        with torch.no_grad():
            best_mode_mu = torch.gather(
                mu, dim=1, 
                index=best_mode_idx.view(B, 1, 1, 1).expand(B, 1, T, D)
            ).squeeze(1)
            
            dist_to_gt = torch.norm(best_mode_mu - gt_traj, dim=-1).mean()
            endpoint_dist = torch.norm(best_mode_mu[:, -1, :] - gt_traj[:, -1, :], dim=-1).mean()
            
            mu_norm = torch.norm(mu, dim=-1).mean()
            sigma_mean = sigma.mean()
            sigma_std = sigma.std()
            
            stats = {
                'nll_no_const': nll_best_mode_no_const.item(),  # Without constant (can be negative)
                'nll_full': loss_nll.item(),  # Proper NLL with constant (always positive, used for optimization)
                'mixture_loss': loss_mixture.item() if isinstance(loss_mixture, torch.Tensor) else loss_mixture,
                'dist_to_gt': dist_to_gt.item(),
                'endpoint_dist': endpoint_dist.item(),
                'mu_norm': mu_norm.item(),
                'sigma_mean': sigma_mean.item(),
                'sigma_std': sigma_std.item(),
                'best_mode_idx': best_mode_idx,  # Keep full [B] array for visualization
                'best_mode_idx_mean': best_mode_idx.float().mean().item(),  
            }
            
            if mixture_weights is not None:
                mixture_entropy = -(mixture_weights * torch.log(mixture_weights + 1e-8)).sum(dim=-1).mean()
                stats['mixture_entropy'] = mixture_entropy.item()
                # Also report alignment with responsibilities
                if train_mixture_weights:
                    stats['responsibility_entropy'] = -(responsibilities * torch.log(responsibilities + 1e-8)).sum(dim=-1).mean().item()
        
        return total_loss, stats
    
    def compute_entropy_loss(self, sigma: torch.Tensor) -> torch.Tensor:
        """Entropy term that keeps sigma from collapsing."""
        # Entropy term: -2 * Σ log(σ) to match NLL scale
        entropy_term = -2.0 * torch.log(sigma + 1e-6).sum(dim=-1)  # [B, K] or [B]
        if self.use_per_timestep_sigma:
            entropy_term = entropy_term.sum(dim=-1)  # [B]
        return entropy_term.mean()
    
    def compute_diversity_loss(
        self, 
        mu: torch.Tensor, 
        margin: float = 5.0,
        use_hinge: bool = True,
        axis: Optional[int] = None,
    ) -> torch.Tensor:
        """Push mode endpoints apart, up to a margin.

        Args:
            mu: [B, K, T, 2]
            margin: wanted separation
            use_hinge: hinge loss if True, RBF energy otherwise
            axis: None for 2D distance, 0 or 1 for a single axis
        """
        B, K, T, D = mu.shape
        
        # Extract endpoints
        if axis is None:
            endpoints = mu[:, :, -1, :]  # [B, K, 2]
        else:
            assert axis in (0, 1), "axis must be 0 (X) or 1 (Y)"
            endpoints = mu[:, :, -1, axis]  # [B, K]
        
        # Use at most 8 modes, for speed
        sample_size = min(K, 8)  # Compute diversity over 8 modes (sufficient for repulsion signal)
        if K > sample_size:
            indices = torch.randperm(K, device=mu.device)[:sample_size]
            endpoints = endpoints[:, indices, ...]
        
        # Pairwise endpoint distances
        if axis is None:
            endpoints_i = endpoints.unsqueeze(2)  # [B, sample_size, 1, 2]
            endpoints_j = endpoints.unsqueeze(1)  # [B, 1, sample_size, 2]
            pairwise_dist = torch.norm(endpoints_i - endpoints_j, dim=-1)  # [B, sample_size, sample_size]
        else:
            endpoints_i = endpoints.unsqueeze(2)  # [B, sample_size, 1]
            endpoints_j = endpoints.unsqueeze(1)  # [B, 1, sample_size]
            pairwise_dist = (endpoints_i - endpoints_j).abs()  # [B, sample_size, sample_size]
        
        # Exclude diagonal (self-distances)
        mask = ~torch.eye(sample_size, device=mu.device, dtype=torch.bool)
        mask = mask.unsqueeze(0)  # [1, sample_size, sample_size]
        
        if use_hinge:
            # Hinge: penalise only distances below the margin
            repulsion = F.relu(margin - pairwise_dist)  # [B, sample_size, sample_size]
            diversity_loss = repulsion.masked_select(mask).mean()
        else:
            # RBF energy
            tau = margin  # Use margin as temperature
            energy = torch.exp(-pairwise_dist ** 2 / tau)  # [B, sample_size, sample_size]
            diversity_loss = energy.masked_select(mask).mean()
        
        return diversity_loss
    
    @staticmethod
    def _soft_histogram_1d(
        values: torch.Tensor,   # [N]
        weights: torch.Tensor,  # [N]
        bins: torch.Tensor      # [B+1]
    ) -> torch.Tensor:
        """Soft histogram with linear assignment to adjacent bins."""
        centers = 0.5 * (bins[:-1] + bins[1:])           # [B]
        widths = (bins[1:] - bins[:-1]).clamp_min(1e-6)  # [B]
        # distance to each center
        d = (values[:, None] - centers[None, :]).abs()   # [N, B]
        w = (1.0 - d / widths[None, :]).clamp(min=0.0)   # [N, B]
        hist = (w * weights[:, None]).sum(dim=0)         # [B]
        return hist
    
    def compute_y_distribution_match_loss(
        self,
        mu: torch.Tensor,                                # [B, K, T, 2]
        mixture_weights: Optional[torch.Tensor],         # [B, K] or None (uniform)
        gt_traj: torch.Tensor,                           # [B, T, 2]
        y_range: Tuple[float, float] = (-30.0, 30.0),
        num_bins: int = 25,
        eps: float = 1e-6,
        target_smoothing: float = 0.02,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Match the lateral endpoint distribution of the prior to the ground truth over the batch.

        Returns the KL divergence and a dictionary of statistics.
        """
        device = mu.device
        B, K, T, _ = mu.shape
        
        # Flatten predicted endpoints across batch and modes
        y_end_pred = mu[:, :, -1, 1].reshape(-1)      # [B*K]
        if mixture_weights is None:
            mixture_weights = torch.full((B, K), 1.0 / K, device=device, dtype=mu.dtype)
        w_pred = mixture_weights.reshape(-1)          # [B*K]
        
        # GT endpoints (one per sample)
        y_end_gt = gt_traj[:, -1, 1].reshape(-1)      # [B]
        w_gt = torch.ones_like(y_end_gt)              # [B]
        
        # Build bins
        y_min, y_max = y_range
        bins = torch.linspace(y_min, y_max, num_bins + 1, device=device, dtype=mu.dtype)
        
        # Build batch-aggregated histograms
        pred_hist = self._soft_histogram_1d(y_end_pred, w_pred, bins)   # [num_bins]
        tgt_hist  = self._soft_histogram_1d(y_end_gt,  w_gt,  bins)     # [num_bins]
        
        # Normalize
        pred_hist = pred_hist / (pred_hist.sum() + eps)
        tgt_hist  = tgt_hist  / (tgt_hist.sum()  + eps)
        
        # Smooth target to avoid brittle spikes
        uniform = torch.full_like(tgt_hist, 1.0 / num_bins)
        tgt_hist = (1 - target_smoothing) * tgt_hist + target_smoothing * uniform
        
        # KL(pred || target)
        loss = F.kl_div((pred_hist + eps).log(), tgt_hist, reduction='sum')
        
        stats = {
            'y_dist_kl': loss.detach(),
            'y_pred_entropy': (-(pred_hist + eps).log() * pred_hist).sum().detach(),
            'y_tgt_entropy': (-(tgt_hist + eps).log() * tgt_hist).sum().detach(),
        }
        return loss, stats
    
    def compute_turn_coverage_loss(
        self,
        mu: torch.Tensor,              # [B, K, T, 2]
        gt_traj: torch.Tensor,         # [B, T, 2]
        y_margin: float = 3.0,         # meters
        overshoot_penalty: float = 0.01,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """For turning samples, require at least one mode to reach the ground-truth lateral offset.

        Returns the hinge loss and a dictionary of statistics.
        """
        y_pred_end = mu[:, :, -1, 1]          # [B, K]
        y_gt_end = gt_traj[:, -1, 1]          # [B]
        
        # Sign and magnitude
        sign = torch.sign(y_gt_end).clamp(min=-1, max=1)  # [-1, 0, 1]
        need = (y_gt_end.abs() > y_margin)                # turning cases
        
        # Best signed coverage over modes
        signed_reach = (y_pred_end * sign[:, None])       # [B, K]
        target_reach = y_gt_end.abs() - y_margin          # [B]
        best = signed_reach.max(dim=1).values             # [B]
        
        # Hinge where we need turn coverage
        gap = (target_reach - best).clamp_min(0.0)        # [B]
        loss = (gap * need.float()).sum() / (need.float().sum().clamp_min(1.0))
        
        # Optional: penalize overshoot to prevent "cheating" with huge |y|
        overshoot = (best - (y_gt_end.abs() + y_margin)).clamp_min(0.0)
        loss = loss + overshoot_penalty * overshoot.mean()
        
        stats = {
            'turn_cov_ratio': need.float().mean().detach(),
            'turn_cov_violation': ((gap > 0) & need).float().sum() / (need.float().sum().clamp_min(1.0)),
            'turn_overshoot': overshoot.mean().detach(),
        }
        return loss, stats
