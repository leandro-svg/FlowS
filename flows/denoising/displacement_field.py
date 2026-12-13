# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch
import numpy as np
from typing import Dict, Tuple

from flows.denoising.flow_matching_core import clamp_t_dt  # Import centralized helper
from flows.denoising.path_schedule import (
    interpolate as ps_interpolate, vel_from_x1 as ps_vel_from_x1,
    euler_step as ps_euler_step,
)

class DisplacementField:
    def __init__(self, model_cfg, num_query, traj_future_frames, traj_waypoint_dim,
                 consistency_every=8, warmup_epochs=5, denoise_timesteps=50,
                 objective: str = 'pred_data',
                 logger=None,
                 clamp_min=-4.0, clamp_max=4.0,
                 fm_cfg=None):
        
        self.model_cfg = model_cfg
        self.fm_cfg = fm_cfg
        self.num_query = num_query
        self.traj_future_frames = traj_future_frames
        self.traj_waypoint_dim = traj_waypoint_dim
        self.consistency_every = consistency_every
        self.warmup_epochs = warmup_epochs
        self.denoise_timesteps = denoise_timesteps
        self.logger = logger
        assert objective in {"pred_vel", "pred_data"}, "objective must be 'pred_vel' or 'pred_data'"
        self.objective = objective
        
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

        # 'linear' (straight paths) or 'cosine' (curved paths)
        self.path_schedule = fm_cfg.get('PATH_SCHEDULE', 'linear') if fm_cfg is not None else 'linear'

        self.current_epoch = 0
        self.displacement_enabled = False
        self._force_enabled = False
        
        self.prior_network = None
        self.use_learned_prior = False
        self.prior_warmup_epochs = 2
        self.prior_freeze_after_epoch = None  # None = never freeze
        self.prior_frozen = False  # Track frozen state
        self.prior_loss_weight = 0.1
        self.prior_entropy_weight = 0.01
        
        self._init_prior_network()
        
        if self.denoise_timesteps < 8: 
            self.denoise_timesteps = 128
        self.log2_sections = int(np.log2(self.denoise_timesteps))
        
        # Optimal-transport mode coupling and online reflow
        self._init_ot_reflow_config()
        
    
    def _init_ot_reflow_config(self):
        """Initialize OT-Reflow configuration from fm_cfg."""
        ot_cfg = self.fm_cfg.get('OT_REFLOW', {}) if self.fm_cfg is not None else {}
        
        # Master enable
        self.ot_reflow_enable = ot_cfg.get('ENABLE', False)
        
        # OT Mode Coupling
        self.ot_coupling_enable = ot_cfg.get('OT_COUPLING', {}).get('ENABLE', True)
        self.ot_spread_beta = ot_cfg.get('OT_COUPLING', {}).get('SPREAD_BETA', 0.2)
        self.ot_spread_mode = ot_cfg.get('OT_COUPLING', {}).get('SPREAD_MODE', 'prior_mean')  # 'prior_mean' | 'kinematic' | 'hybrid'
        self.ot_sinkhorn_eps = ot_cfg.get('OT_COUPLING', {}).get('SINKHORN_EPS', 0.05)
        self.ot_sinkhorn_iters = ot_cfg.get('OT_COUPLING', {}).get('SINKHORN_ITERS', 20)
        self.ot_coupling_fraction = ot_cfg.get('OT_COUPLING', {}).get('FRACTION', 1.0)  # Fraction of flow samples that use OT coupling (rest use standard)
        
        # Online Reflow
        self.reflow_enable = ot_cfg.get('REFLOW', {}).get('ENABLE', True)
        self.reflow_fraction = ot_cfg.get('REFLOW', {}).get('FRACTION', 0.25)  # Fraction of batch for reflow
        self.reflow_teacher_steps = ot_cfg.get('REFLOW', {}).get('TEACHER_STEPS', 8)
        self.reflow_warmup_epochs = ot_cfg.get('REFLOW', {}).get('WARMUP_EPOCHS', 2)
        self.reflow_use_ema = ot_cfg.get('REFLOW', {}).get('USE_EMA_TEACHER', False)
        
        # Curriculum / Ramping
        self.ot_reflow_warmup_epochs = ot_cfg.get('WARMUP_EPOCHS', 1)
        self.ot_reflow_ramp_epochs = ot_cfg.get('RAMP_EPOCHS', 3)
        
        # Logging flag
        self._ot_reflow_logged = False
        
        if self.logger and self.ot_reflow_enable:
            self.logger.info(f"OT-Reflow ENABLED:")
            self.logger.info(f"   OT Coupling: enable={self.ot_coupling_enable}, beta={self.ot_spread_beta}, "
                           f"mode={self.ot_spread_mode}, eps={self.ot_sinkhorn_eps}")
            self.logger.info(f"   Reflow: enable={self.reflow_enable}, fraction={self.reflow_fraction}, "
                           f"teacher_steps={self.reflow_teacher_steps}, warmup={self.reflow_warmup_epochs}")
            self.logger.info(f"   Curriculum: warmup={self.ot_reflow_warmup_epochs}, ramp={self.ot_reflow_ramp_epochs}")

    def _init_prior_network(self):
        """Initialize learned prior network if enabled in config."""
        # fm_cfg is the current location, model_cfg the old one
        if self.fm_cfg is not None:
            use_prior = self.fm_cfg.get('USE_LEARNED_PRIOR', False)
            prior_cfg = self.fm_cfg.get('PRIOR_NETWORK', {})
        else:
            use_prior = self.model_cfg.get('USE_LEARNED_PRIOR', False)
            prior_cfg = self.model_cfg.get('PRIOR_NETWORK', {})
        
        if not use_prior:
            if self.logger:
                self.logger.info("Learned prior network DISABLED (USE_LEARNED_PRIOR=False)")
            return
        
        if not prior_cfg.get('USE_V2_ENHANCED', False):
            raise ValueError("Only the v2 prior network is supported (set PRIOR_NETWORK.USE_V2_ENHANCED: True)")

        context_dim = prior_cfg.get('CONTEXT_DIM', 256)
        
        from flows.models.prior_network_v2 import EnhancedConditionalPriorNetwork
        
        self.prior_network = EnhancedConditionalPriorNetwork(
            context_dim=context_dim,
            num_query=self.num_query,
            num_future_frames=self.traj_future_frames,
            hidden_dim=prior_cfg.get('HIDDEN_DIM', 128),
            num_layers=prior_cfg.get('NUM_LAYERS', 2),
            dropout=prior_cfg.get('DROPOUT', 0.15),
            init_sigma=prior_cfg.get('INIT_SIGMA', -0.5),
            use_mode_embeddings=prior_cfg.get('USE_MODE_EMBEDDINGS', True),
            use_per_timestep_sigma=prior_cfg.get('USE_PER_TIMESTEP_SIGMA', True),
            use_mixture_weights=prior_cfg.get('USE_MIXTURE_WEIGHTS', True),
            mixture_temp=prior_cfg.get('MIXTURE_TEMP', 1.3),  # >1.0 = softer, more diverse
        )
        self.prior_diversity_weight = prior_cfg.get('DIVERSITY_WEIGHT', 0.001)
        self.prior_diversity_margin = prior_cfg.get('DIVERSITY_MARGIN', 5.0)
        self.prior_diversity_use_hinge = prior_cfg.get('DIVERSITY_USE_HINGE', True)
        # Y-diversity: lateral (axis=1) endpoint repulsion for Waymo mode diversity
        self.prior_y_diversity_weight = prior_cfg.get('Y_DIVERSITY_WEIGHT', 0.02)
        self.prior_y_diversity_margin = prior_cfg.get('Y_DIVERSITY_MARGIN', 3.0)
        self.prior_y_diversity_axis = prior_cfg.get('Y_DIVERSITY_AXIS', 1)  # 0=X, 1=Y, None=2D
        # Y-distribution matching: pull prior toward dataset lateral distribution
        self.prior_y_dist_match_weight = prior_cfg.get('Y_DIST_MATCH_WEIGHT', 0.02)
        self.prior_y_range = tuple(prior_cfg.get('Y_RANGE', [-30.0, 30.0]))
        self.prior_y_num_bins = prior_cfg.get('Y_NUM_BINS', 25)
        # Turn coverage: guarantee at least one mode for turning agents
        self.prior_turn_cov_weight = prior_cfg.get('TURN_COV_WEIGHT', 0.02)
        self.prior_turn_cov_margin = prior_cfg.get('TURN_COV_MARGIN', 3.0)
        self.prior_detach_from_cfm = prior_cfg.get('DETACH_PRIOR_FROM_CFM', True)  # DEFAULT: Detach prior from CFM gradients
        self.prior_train_mixture_weights = prior_cfg.get('TRAIN_MIXTURE_WEIGHTS', True)
        self.prior_mixture_loss_weight = prior_cfg.get('MIXTURE_LOSS_WEIGHT', 0.05)
        self.prior_mixture_temperature = prior_cfg.get('MIXTURE_TEMPERATURE', 1.0)

        self.use_learned_prior = True
        self.prior_warmup_epochs = prior_cfg.get('WARMUP_EPOCHS', 2)
        self.prior_freeze_after_epoch = prior_cfg.get('FREEZE_AFTER_EPOCH', None)  # None = never freeze
        self.prior_loss_weight = prior_cfg.get('LOSS_WEIGHT', 0.1)
        self.prior_entropy_weight = prior_cfg.get('ENTROPY_WEIGHT', 0.01)
        
        # Sampling configuration
        sampling_cfg = self.fm_cfg.get('DISPLACEMENT_SAMPLING', {}) if self.fm_cfg else {}
        self.prior_tau = sampling_cfg.get('PRIOR_TAU', 1.0)
        self.prior_sigma_min = prior_cfg.get('SIGMA_MIN', None)
        self.prior_sigma_max = prior_cfg.get('SIGMA_MAX', None)  # ADDED: Maximum sigma constraint

        if self.logger:
            param_count = sum(p.numel() for p in self.prior_network.parameters())
            self.logger.info(f"Prior network initialized: "
                           f"hidden_dim={prior_cfg.get('HIDDEN_DIM', 128)}, "
                           f"num_layers={prior_cfg.get('NUM_LAYERS', 2)}, "
                           f"warmup_epochs={self.prior_warmup_epochs}, "
                           f"init_sigma={prior_cfg.get('INIT_SIGMA', -0.5)}")
            self.logger.info(f"   Prior network parameters: {param_count:,}")
            self.logger.info(f"   detach_from_cfm={self.prior_detach_from_cfm}, "
                           f"diversity_weight={self.prior_diversity_weight}")

    def set_epoch(self, epoch: int):
        self.current_epoch = epoch
        
        # Freeze the prior once epoch > FREEZE_AFTER_EPOCH
        if (self.prior_network is not None and 
            self.prior_freeze_after_epoch is not None and 
            epoch > self.prior_freeze_after_epoch and 
            not self.prior_frozen):
            
            # Freeze all prior network parameters
            for param in self.prior_network.parameters():
                param.requires_grad = False
            
            self.prior_frozen = True
            if self.logger:
                self.logger.info(f"PRIOR NETWORK FROZEN at epoch {epoch} (freeze_after={self.prior_freeze_after_epoch})")
                self.logger.info(f"   Prior will continue to generate samples but will not be updated")
        
        # Enable displacement training after warmup
        self.displacement_enabled = (epoch >= self.warmup_epochs) or self._force_enabled

    def generate_consistency_targets(self, batch_dict: Dict, model_forward_fn) -> Dict:
        if not self.displacement_enabled:
            return batch_dict
        
        if 'input_dict' in batch_dict and 'center_objects_id' in batch_dict['input_dict']:
            actual_batch_size = len(batch_dict['input_dict']['center_objects_id'])
        else:
            actual_batch_size = sum(batch_dict.get('batch_sample_count', []))
        consistency_size = actual_batch_size // self.consistency_every
        flow_size = actual_batch_size - consistency_size
        mixed_targets = self._generate_mixed_targets_full_batch(
            batch_dict, consistency_size, flow_size, model_forward_fn
        )
        
        batch_dict['denoiser_dict'].update(mixed_targets)
        batch_dict['displacement_mixed'] = True
        batch_dict['consistency_size'] = consistency_size
        batch_dict['flow_size'] = flow_size
        
        # Store OT-Reflow composition for logging
        if 'ot_reflow_mask' in mixed_targets:
            batch_dict['ot_reflow_mask'] = mixed_targets['ot_reflow_mask']
        
        return batch_dict
    
    def _generate_self_teacher_targets(self, batch_dict: Dict, consistency_size: int, model_forward_fn) -> Dict:
        """Self-teacher targets: two half steps of the field, averaged, over dyadic step sizes."""
        if consistency_size <= 0:
            return {}

        gt_traj = batch_dict['denoiser_dict']['gt_traj_normalized']  # [B, T, D]
        B_total, T, D = gt_traj.shape
        device = gt_traj.device
        K = self.num_query

        gt_boot = gt_traj[:consistency_size]  # [B_boot, T, D]
        
        # Step sizes are powers of 1/2
        samples_per_dt = consistency_size // self.log2_sections
        dt_base = []
        for dt_power in range(self.log2_sections):
            dt_base.extend([self.log2_sections - 1 - dt_power] * samples_per_dt)
        remaining = consistency_size - len(dt_base)
        if remaining > 0:
            dt_base.extend([0] * remaining) 
        dt_base = torch.tensor(dt_base[:consistency_size], device=device, dtype=torch.float32)
        
        perm = torch.randperm(consistency_size, device=device)
        dt_base = dt_base[perm]
        dt_full = 1.0 / (2.0 ** dt_base)                      # d: [1, 1/2, 1/4, 1/8, ...]
        dt_half = dt_full * 0.5                               # d/2

        dt_sections = (2.0 ** dt_base).long()                 # [1, 2, 4, 8, 16, 32, ...]
        t_int = torch.floor(torch.rand_like(dt_sections, dtype=torch.float32) * dt_sections.float()).long()
        t = t_int.float() / dt_sections.float()
        
        t, dt_full, den, alpha_full = clamp_t_dt(t, dt_full)
        _, dt_half, _, alpha_half = clamp_t_dt(t, dt_half)

        # Draw x0 the same way as standard flow matching
        gt_boot_4d = gt_boot.unsqueeze(1).expand(-1, K, -1, -1)  # [B_boot, K, T, D]
        
        # Extract prior network info from parent
        prior_network = getattr(self, 'prior_network', None)
        current_epoch = getattr(self, 'current_epoch', 0)
        prior_warmup = getattr(self, 'prior_warmup_epochs', 2)
        detach_prior = getattr(self, 'prior_detach_from_cfm', False)
        prior_tau = getattr(self, 'prior_tau', 1.0)
        prior_sigma_min = getattr(self, 'prior_sigma_min', None)
        prior_sigma_max = getattr(self, 'prior_sigma_max', None)
        
        mini_batch = self._prepare_model_batch(batch_dict, consistency_size)
        # CONSISTENCY_USE_PRIOR=1 (paper setting): draw x0 from the learned prior instead of N(0, I)
        if os.environ.get('CONSISTENCY_USE_PRIOR', '0') == '1':
            _eo = batch_dict.get('encoder_output', None)
            if _eo is not None and 'center_objects_feature' in _eo:
                mini_batch.setdefault('encoder_output', {})
                mini_batch['encoder_output']['center_objects_feature'] = \
                    _eo['center_objects_feature'][:consistency_size]
        use_prior = (
            prior_network is not None
            and mini_batch is not None
            and 'encoder_output' in mini_batch
            and 'center_objects_feature' in mini_batch['encoder_output']
            and current_epoch >= prior_warmup
        )
        
        if use_prior:
            # Optionally block CFM gradients into the prior
            with torch.set_grad_enabled(torch.is_grad_enabled() and not detach_prior):
                context = mini_batch['encoder_output']['center_objects_feature']
                epsilon = torch.randn(consistency_size, K, T, D, device=device)
                x0_4d, _, _, _, _ = prior_network.sample(
                    context,
                    epsilon=epsilon,
                    detach_prior=detach_prior,
                    tau=prior_tau,
                    sigma_min=prior_sigma_min,
                    sigma_max=prior_sigma_max,
                )  # [consistency_size, K, T, D]
        else:
            x0_4d = torch.randn_like(gt_boot_4d)  # [B_boot, K, T, D]

        t_exp = t.view(-1, 1, 1, 1)
        x_t_4d = ps_interpolate(x0_4d, gt_boot_4d, t_exp, schedule=self.path_schedule)  # [B_boot, K, T, D]

        batch_step1 = self._prepare_model_batch(batch_dict, consistency_size)
        batch_step1['denoiser_dict_ctc_1'] = {
            'gt_traj_metric': batch_dict['denoiser_dict']['gt_traj_metric'][:consistency_size],
            'gt_traj_normalized': gt_boot,
            'gt_traj_mask': batch_dict['denoiser_dict']['gt_traj_mask'][:consistency_size],
            'denoiser_t': t,
            'denoiser_x': x_t_4d,
            'denoiser_gt_vel': torch.zeros_like(x_t_4d),
            'denoiser_target': x_t_4d, 
            'denoiser_l_weight': torch.ones_like(t),
            'denoiser_dt': dt_half,     
            'last_step': torch.zeros_like(t, dtype=torch.bool),
        }
        batch_step1 = model_forward_fn(batch_step1)
        v_b1 = self._extract_velocity(batch_step1, x_t_4d, t)

        x_mid = x_t_4d + dt_half.view(-1, 1, 1, 1) * v_b1
        x_mid = torch.clamp(x_mid, self.clamp_min, self.clamp_max)

        batch_step2 = self._prepare_model_batch(batch_dict, consistency_size)
        batch_step2['denoiser_dict_ctc_1'] = {
            'gt_traj_metric': batch_dict['denoiser_dict']['gt_traj_metric'][:consistency_size],
            'gt_traj_normalized': gt_boot,
            'gt_traj_mask': batch_dict['denoiser_dict']['gt_traj_mask'][:consistency_size],
            'denoiser_t': t + dt_half,
            'denoiser_x': x_mid,
            'denoiser_gt_vel': torch.zeros_like(x_mid),
            'denoiser_target': x_mid,
            'denoiser_l_weight': torch.ones_like(t),
            'denoiser_dt': dt_half,
            'last_step': torch.zeros_like(t, dtype=torch.bool),
        }
        batch_step2 = model_forward_fn(batch_step2)
        v_b2 = self._extract_velocity(batch_step2, x_mid, t + dt_half)

        v_target = 0.5 * (v_b1 + v_b2)

        v_target = torch.clamp(v_target, self.clamp_min, self.clamp_max)
        x_consistency_target = x_t_4d + dt_full.view(-1, 1, 1, 1) * v_target
        x_consistency_target = torch.clamp(x_consistency_target, self.clamp_min, self.clamp_max)

        max_time = (t + dt_full).max().item()
        assert max_time <= 1 + 1e-6, f"Invalid time invariant: max(t + dt) = {max_time} > 1"

        return {
            'consistency_mask': torch.ones(consistency_size, dtype=torch.bool, device=device),
            'x_t': x_t_4d,                 
            'v_target': v_target,         
            't': t,
            'dt': dt_full,                
            'dt_power': dt_base,           
            'gt_x1': gt_boot,            
            'x_consistency_target': x_consistency_target,  
        }
    
    def _generate_flow_targets(self, batch_dict: Dict, flow_size: int) -> Dict:
        """Generate flow matching targets for remaining samples."""
        if flow_size <= 0:
            return {}
        gt = batch_dict['denoiser_dict']['gt_traj_normalized']
        B, T, D = gt.shape
        device = gt.device
        K = self.num_query
        idx_start = B - flow_size
        x1 = gt[idx_start:]  # [flow_size, T, D]
        
        prior_network = getattr(self, 'prior_network', None)
        current_epoch = getattr(self, 'current_epoch', 0)
        prior_warmup = getattr(self, 'prior_warmup_epochs', 2)
        detach_prior = getattr(self, 'prior_detach_from_cfm', False)
        prior_tau = getattr(self, 'prior_tau', 1.0)
        prior_sigma_min = getattr(self, 'prior_sigma_min', None)
        prior_sigma_max = getattr(self, 'prior_sigma_max', None)
        
        mini_batch = {
            'batch_sample_count': [flow_size],
            'encoder_output': {},
            'denoiser_dict': {
                'gt_traj_normalized': x1,
            }
        }
        
        if 'encoder_output' in batch_dict and 'center_objects_feature' in batch_dict['encoder_output']:
            context_full = batch_dict['encoder_output']['center_objects_feature']
            mini_batch['encoder_output']['center_objects_feature'] = context_full[idx_start:]
        use_prior = (
            prior_network is not None 
            and 'center_objects_feature' in mini_batch['encoder_output']
            and current_epoch >= prior_warmup
        )
        
        if use_prior:
            # Optionally block CFM gradients into the prior
            with torch.set_grad_enabled(torch.is_grad_enabled() and not detach_prior):
                context = mini_batch['encoder_output']['center_objects_feature']
                epsilon = torch.randn(flow_size, K, T, D, device=device)
                x0_4d, _, _, _, _ = prior_network.sample(
                    context,
                    epsilon=epsilon,
                    detach_prior=detach_prior,
                    tau=prior_tau,
                    sigma_min=prior_sigma_min,
                    sigma_max=prior_sigma_max,
                )  # [flow_size, K, T, D]
        else:
            x0_4d = torch.randn(flow_size, K, T, D, device=device)
        
        t = torch.rand(flow_size, device=device)
        t_exp = t.view(-1, 1, 1, 1)
        x1_4d = x1.unsqueeze(1).expand(-1, K, -1, -1)
        x_t_4d = ps_interpolate(x0_4d, x1_4d, t_exp, schedule=self.path_schedule)

        # Compute FM velocity using path schedule
        v_fm = ps_vel_from_x1(x1_4d, x_t_4d, t_exp, schedule=self.path_schedule)  # [flow_size, K, T, D]

        return {
            'consistency_mask': torch.zeros(flow_size, dtype=torch.bool, device=device),
            'x_t': x_t_4d,
            'v_target': v_fm,
            't': t,
            'dt': torch.zeros(flow_size, device=device),            # d=0 (flow)
            'gt_x1': x1,
        }
    
    
    def compute_displacement_losses(self, batch_dict: Dict) -> Dict[str, torch.Tensor]:
        losses = {}
        
        if 'denoiser_dict' not in batch_dict or 'consistency_mask' not in batch_dict['denoiser_dict']:
            return losses
        
        consistency_mask = batch_dict['denoiser_dict']['consistency_mask']
        
        if consistency_mask.numel() > 0:
            consistency_ratio = consistency_mask.float().mean().item()
            losses['consistency_ratio'] = torch.tensor(consistency_ratio)
            
            flow_ratio = 1 - consistency_ratio 
            losses['flow_ratio'] = torch.tensor(flow_ratio)
            if 'per_sample_loss' in batch_dict.get('denoiser_dict', {}):
                per_sample_loss = batch_dict['denoiser_dict']['per_sample_loss']
                consistency_loss = per_sample_loss[consistency_mask].mean() if consistency_mask.any() else torch.tensor(0.0)
                flow_loss = per_sample_loss[~consistency_mask].mean() if (~consistency_mask).any() else torch.tensor(0.0)
                
                losses['consistency_loss'] = consistency_loss
                losses['flow_loss'] = flow_loss
        
        # OT-Reflow composition logging
        if 'ot_reflow_mask' in batch_dict:
            ot_mask = batch_dict['ot_reflow_mask']
            total = max(ot_mask.numel(), 1)
            losses['ot_reflow/consistency_frac'] = torch.tensor((ot_mask == 1).sum().item() / total)
            losses['ot_reflow/ot_coupled_frac'] = torch.tensor((ot_mask == 2).sum().item() / total)
            losses['ot_reflow/reflow_frac'] = torch.tensor((ot_mask == 3).sum().item() / total)
            losses['ot_reflow/standard_flow_frac'] = torch.tensor((ot_mask == 0).sum().item() / total)
            losses['ot_reflow/progress'] = torch.tensor(self._get_ot_reflow_progress())
        
        return losses

    def _sinkhorn_ot(self, cost: torch.Tensor, eps: float = 0.05, iters: int = 20) -> torch.Tensor:
        B, K1, K2 = cost.shape
        assert K1 == K2, "Only square cost supported for simplicity"
        log_K = -cost / max(eps, 1e-6)
        u = torch.zeros(B, K1, device=cost.device)
        v = torch.zeros(B, K2, device=cost.device)
        log_marginal = torch.zeros(B, K1, device=cost.device)  # Renamed from 'ones' to 'log_marginal'
        for _ in range(iters):
            u = log_marginal - torch.logsumexp(log_K + v[:, None, :], dim=2)
            v = log_marginal - torch.logsumexp(log_K + u[:, :, None], dim=1)
        P = torch.exp(log_K + u[:, :, None] + v[:, None, :]).clamp(min=1e-8)
        return P

    def compute_prior_loss(self, batch_dict: Dict) -> Dict[str, torch.Tensor]:
        """Prior loss: at least one of the K modes should match the ground-truth trajectory.

        Returns a dictionary with the losses and statistics.
        """
        if self.prior_network is None or not self.use_learned_prior:
            return {}
        
        if self.current_epoch < self.prior_warmup_epochs:
            return {}
        
        if self.prior_frozen:
            return {}
        
        device = batch_dict['encoder_output']['center_objects_feature'].device
        context = batch_dict['encoder_output']['center_objects_feature']  # [B, D]
        gt_traj = batch_dict['denoiser_dict']['gt_traj_normalized']  # [B, T, 2]
        
        mu, log_sigma, mixture_weights = self.prior_network(context)  # [B, K, T, 2], [B, K, T] or [B, K], [B, K]
        
        sigma = torch.exp(log_sigma)
        
        if mixture_weights is not None:
            loss_nll, stats = self.prior_network.compute_nll_loss(
                mu, sigma, gt_traj, 
                mixture_weights=mixture_weights,
                train_mixture_weights=self.prior_train_mixture_weights,
                mixture_loss_weight=self.prior_mixture_loss_weight,
                mixture_temperature=self.prior_mixture_temperature,
            )
        else:
            loss_nll, stats = self.prior_network.compute_nll_loss(mu, sigma, gt_traj)
        
        loss_entropy = self.prior_network.compute_entropy_loss(sigma)
        
        loss_diversity = torch.tensor(0.0, device=device)
        if self.prior_diversity_weight > 0:
            # Track batch counter (use context hash to ensure consistency across calls)
            if not hasattr(self, '_diversity_batch_counter'):
                self._diversity_batch_counter = 0
            self._diversity_batch_counter += 1

            # Compute diversity loss every 3 batches (reduces K×K comparisons)
            if self._diversity_batch_counter % 3 == 1:
                loss_diversity = self.prior_network.compute_diversity_loss(
                    mu,
                    margin=self.prior_diversity_margin,
                    use_hinge=self.prior_diversity_use_hinge,
                )
            # Else: loss_diversity = 0.0 (no diversity gradient this batch)

        # Y-diversity: lateral endpoint spread for Waymo mode diversity requirements
        loss_y_diversity = torch.tensor(0.0, device=device)
        if self.prior_y_diversity_weight > 0:
            # Compute Y-diversity every batch (cheap: axis-specific, bounded hinge)
            loss_y_diversity = self.prior_network.compute_diversity_loss(
                mu,
                margin=self.prior_y_diversity_margin,
                use_hinge=True,  # Always use hinge for Y (bounded repulsion)
                axis=self.prior_y_diversity_axis,
            )
        
        # Y-distribution matching: pull prior toward batch lateral distribution
        loss_y_dist_match = torch.tensor(0.0, device=device)
        y_dist_stats = {}
        if self.prior_y_dist_match_weight > 0:
            loss_y_dist_match, y_dist_stats = self.prior_network.compute_y_distribution_match_loss(
                mu, mixture_weights, gt_traj,
                y_range=self.prior_y_range,
                num_bins=self.prior_y_num_bins,
            )
        
        # Turn coverage: guarantee at least one mode reaches GT lateral magnitude
        loss_turn_cov = torch.tensor(0.0, device=device)
        turn_cov_stats = {}
        if self.prior_turn_cov_weight > 0:
            loss_turn_cov, turn_cov_stats = self.prior_network.compute_turn_coverage_loss(
                mu, gt_traj,
                y_margin=self.prior_turn_cov_margin,
            )
        
        total_loss = (
            self.prior_loss_weight * loss_nll + 
            self.prior_entropy_weight * loss_entropy +
            self.prior_diversity_weight * loss_diversity +
            self.prior_y_diversity_weight * loss_y_diversity +
            self.prior_y_dist_match_weight * loss_y_dist_match +
            self.prior_turn_cov_weight * loss_turn_cov
        )
        
        loss_dict = {
            'loss_prior_total': total_loss,
            'loss_prior_nll': loss_nll,
            'loss_prior_entropy': loss_entropy,
            'prior_nll_no_const': torch.tensor(stats['nll_no_const'], device=device),  # Can be negative
            'prior_nll_full': torch.tensor(stats['nll_full'], device=device),  # Proper NLL (always positive)
            'prior_dist_to_gt': torch.tensor(stats['dist_to_gt'], device=device),
            'prior_endpoint_dist': torch.tensor(stats['endpoint_dist'], device=device),
            'prior_mu_norm': torch.tensor(stats['mu_norm'], device=device),
            'prior_sigma_mean': torch.tensor(stats['sigma_mean'], device=device),
            'prior_sigma_std': torch.tensor(stats['sigma_std'], device=device),
        }
        
        loss_dict['loss_prior_diversity'] = loss_diversity
        loss_dict['loss_prior_y_diversity'] = loss_y_diversity  # Track Y-axis endpoint spread
        loss_dict['loss_prior_y_dist_match'] = loss_y_dist_match  # Y-distribution matching
        loss_dict['loss_prior_turn_cov'] = loss_turn_cov  # Turn coverage hinge
        # Add stats from new losses
        for k, v in y_dist_stats.items():
            loss_dict[f'prior_{k}'] = v
        for k, v in turn_cov_stats.items():
            loss_dict[f'prior_{k}'] = v
        if mixture_weights is not None:
            loss_dict['prior_mixture_entropy'] = torch.tensor(stats.get('mixture_entropy', 0.0), device=device)
            if 'mixture_loss' in stats:
                loss_dict['loss_prior_mixture'] = torch.tensor(stats['mixture_loss'], device=device)
            if 'responsibility_entropy' in stats:
                loss_dict['prior_responsibility_entropy'] = torch.tensor(stats['responsibility_entropy'], device=device)
    
        return loss_dict

    
    def get_parameter_count(self):
        prior_params = 0
        if self.prior_network is not None:
            prior_params = sum(p.numel() for p in self.prior_network.parameters())
        return prior_params
    
    def named_parameters(self, prefix: str = '', recurse: bool = True):
        if self.prior_network is not None:
            for name, param in self.prior_network.named_parameters(prefix=f'{prefix}prior_network.', recurse=recurse):
                yield name, param 
        
    def displacement_sample(
        self,
        batch_dict: Dict,
        num_steps: int = 1,
        model=None,
        *,
        model_pred_fn=None,  # callable(x, t, batch_dict, last_step, dt) -> ModelPrediction
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size = sum(batch_dict['batch_sample_count'])
        device = next(model.parameters()).device
        shape = (batch_size, self.num_query, self.traj_future_frames, self.traj_waypoint_dim)

        if 'encoder_output' not in batch_dict:
            batch_dict = model.context_encoder(batch_dict)

        B, K, T, D = shape

        # ANCHOR_EVAL_TOPK (off by default): keep only K' < K modes at inference.
        # The decoder selects the same modes, see anchor_subset.py.
        from flows.utils.anchor_subset import anchor_eval_topk, per_sample_indices, gather_modes
        _anchor_topk = anchor_eval_topk()
        _anchor_idx = None
        if 0 < _anchor_topk < K:
            _dec = getattr(model, 'denoising_decoder', None)
            _ipd = getattr(_dec, 'intention_points', None) if _dec is not None else None
            if _ipd is None:
                raise RuntimeError(
                    'ANCHOR_EVAL_TOPK is set but model.denoising_decoder.intention_points '
                    'was not found — cannot build a mode subset consistent with the decoder. '
                    'Unset ANCHOR_EVAL_TOPK or fix the model attribute path.')
            _obj_types = batch_dict['input_dict']['center_objects_type']
            _anchor_idx = per_sample_indices(_ipd, _obj_types, _anchor_topk, device)  # [B, K']
            K = _anchor_topk
            shape = (batch_size, K, T, D)
            if not hasattr(self, '_anchor_topk_logged'):
                self._anchor_topk_logged = True
                _msg = (f'[ANCHOR_EVAL_TOPK] Inference-time anchor subsampling ACTIVE: '
                        f'K\'={_anchor_topk} of {self.num_query} modes (per-type FPS subset).')
                (self.logger.info if self.logger else print)(_msg)

        # Initial state: learned prior if available and past warmup, else Gaussian
        use_prior = self.prior_network is not None and self.current_epoch >= self.prior_warmup_epochs
        if use_prior:
            context = batch_dict['encoder_output']['center_objects_feature']  # [B, D]
            x0, _, _, _, _ = self.prior_network.sample(
                context,
                detach_prior=self.prior_detach_from_cfm,
                tau=self.prior_tau,
                sigma_min=self.prior_sigma_min,
                sigma_max=self.prior_sigma_max,
            )

            if _anchor_idx is not None:
                x0 = gather_modes(x0, _anchor_idx)
        else:
            x0 = torch.randn(shape, device=device)

        if not hasattr(self, '_eval_source_logged') and self.logger:
            self.logger.info(f"Sampling x0 from {'the learned prior' if use_prior else 'a standard Gaussian'}")
            self._eval_source_logged = True

        # Helper function to call model and get predictions
        def call_model(x_curr, t_curr, is_last_step, dt_step_val):
            """Call model and return predictions."""
            t_tensor = torch.full((batch_size,), t_curr, device=device) if isinstance(t_curr, float) else t_curr
            dt_tensor = torch.full((batch_size,), dt_step_val, device=device) if isinstance(dt_step_val, float) else dt_step_val
            last_step_tensor = torch.full((batch_size,), is_last_step, device=device, dtype=torch.bool)
            
            batch_dict['denoiser_dict'] = batch_dict.get('denoiser_dict', {})
            batch_dict['denoiser_dict'].update({
                'denoiser_t': t_tensor,
                'denoiser_t_raw': t_tensor,
                'denoiser_x': x_curr,
                'denoiser_dt': dt_tensor,
                'last_step': last_step_tensor,
            })
            
            was_training = model.training
            model.eval()
            with torch.no_grad():
                preds = model_pred_fn(x_curr, t_tensor, batch_dict, last_step_tensor, dt=dt_tensor)

            if was_training:
                model.train()
                
            return preds

        # 1-STEP: Direct endpoint prediction (restores baseline performance)
        steps = int(max(1, num_steps))
        # Pass the step size d to the model (USE_DT_CONDITIONING=0 passes d = 0)
        _use_dt_cond = os.environ.get('USE_DT_CONDITIONING', '1') != '0'

        if steps == 1:
            _dt_one = 1.0 if _use_dt_cond else 0.0
            preds = call_model(x0, 0.0, is_last_step=True, dt_step_val=_dt_one)
            final_traj = preds.pred_data
            final_scores = preds.x_cls

            if final_scores.dim() > 2:
                final_scores = final_scores.max(dim=-1).values

            return final_traj, final_scores

        # Several steps: Euler integration. The decoder predicts the endpoint X_1, so
        # x_{t+dt} = (1 - alpha) * x_t + alpha * X_1 with alpha = dt / (1 - t)
        x_curr = x0
        t_curr = 0.0
        final_scores = None

        for step_idx in range(steps):
            remaining_steps = steps - step_idx
            is_last = (step_idx == steps - 1)

            # Uniform time stepping: dt = remaining_time / remaining_steps
            dt_step = (1.0 - t_curr) / remaining_steps if remaining_steps > 0 else 0.0

            # Pass the step size d to the model (USE_DT_CONDITIONING=0 passes d = 0)
            _dt_step_val = dt_step if _use_dt_cond else 0.0
            preds = call_model(x_curr, t_curr, is_last_step=is_last, dt_step_val=_dt_step_val)

            x1_pred = preds.pred_data   # X_1 prediction (endpoint)
            x_cls = preds.x_cls

            if is_last:
                # Last step: use X_1 directly
                x_curr = x1_pred
                final_scores = x_cls
            else:
                # Intermediate step: Euler integration using path schedule
                t_tensor = torch.tensor(t_curr, device=device)
                dt_tensor = torch.tensor(dt_step, device=device)
                x_curr = ps_euler_step(x_curr, x1_pred, t_tensor, dt_tensor, schedule=self.path_schedule)
                t_curr = min(t_curr + dt_step, 1.0 - 1e-6)

        final_traj = x_curr
        if final_scores is None:
            final_scores = x_cls
        if final_scores.dim() > 2:
            final_scores = final_scores.max(dim=-1).values  # [B, K]

        if final_scores.dim() != 2:
            raise ValueError(f"Final scores must be [B, K], got shape {final_scores.shape}")

        return final_traj, final_scores

    def _prepare_model_batch(self, batch_dict: Dict, batch_size: int) -> Dict:
        temp_batch_dict = {
            'batch_sample_count': [batch_size],
            'cur_epoch': batch_dict.get('cur_epoch', 0),
        }
        
        temp_batch_dict['input_dict'] = {}
        if 'input_dict' in batch_dict:
            for k, v in batch_dict['input_dict'].items():
                if isinstance(v, torch.Tensor):
                    if len(v.shape) > 0 and v.shape[0] >= batch_size:
                        temp_batch_dict['input_dict'][k] = v[:batch_size]
                    else:
                        temp_batch_dict['input_dict'][k] = v
                elif isinstance(v, (list, tuple)):
                    if len(v) >= batch_size:
                        temp_batch_dict['input_dict'][k] = list(v[:batch_size])
                    else:
                        temp_batch_dict['input_dict'][k] = list(v)
                elif isinstance(v, np.ndarray):
                    if len(v) >= batch_size:
                        temp_batch_dict['input_dict'][k] = v[:batch_size].copy()
                    else:
                        temp_batch_dict['input_dict'][k] = v.copy()
                else:
                    temp_batch_dict['input_dict'][k] = v
        
        return temp_batch_dict

    def _extract_velocity(self, batch_dict: Dict, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Velocity implied by the model prediction."""
        if 'denoiser_output_ctc_1' in batch_dict:
            pred = batch_dict['denoiser_output_ctc_1']['denoised_x']  # [B, K, T*D] or [B, K, T, D]
            dt = batch_dict['denoiser_dict_ctc_1'].get('denoiser_dt', None)
        elif 'denoiser_output' in batch_dict:
            pred = batch_dict['denoiser_output']['denoised_x']
            dt = batch_dict.get('denoiser_dict', {}).get('denoiser_dt', None)

        
        if len(pred.shape) == 3 and len(x_t.shape) == 4:  # pred: [B, K, T*D], x_t: [B, K, T, D]
            B, K, T_times_D = pred.shape
            T = T_times_D // self.traj_waypoint_dim
            pred = pred.reshape(B, K, T, self.traj_waypoint_dim)
        elif len(pred.shape) == 4:
            pass


        t_clamped = t.clamp(0.0, 1.0 - 1e-8)
        t_exp = t_clamped.view(-1, 1, 1, 1).expand_as(pred)
        v = ps_vel_from_x1(pred, x_t, t_exp, schedule=self.path_schedule)

        return v
    
    def _get_ot_reflow_progress(self) -> float:
        """Get OT-Reflow curriculum progress [0, 1]."""
        if not self.ot_reflow_enable:
            return 0.0
        epoch = self.current_epoch
        warmup = self.ot_reflow_warmup_epochs
        ramp = max(1, self.ot_reflow_ramp_epochs)
        if epoch < warmup:
            return 0.0
        return min(1.0, (epoch - warmup) / ramp)

    def _generate_spread_targets(self, gt_traj: torch.Tensor, mu: torch.Tensor, 
                                  sigma: torch.Tensor, mixture_weights: torch.Tensor = None) -> torch.Tensor:
        """Build K spread targets around the ground truth from the prior.

        gt_traj [B, T, D], mu [B, K, T, D], sigma [B, K, T] or [B, K] -> [B, K, T, D]
        """
        B, T, D = gt_traj.shape
        K = mu.shape[1]
        device = gt_traj.device
        beta = self.ot_spread_beta
        
        gt_expanded = gt_traj.unsqueeze(1).expand(-1, K, -1, -1)  # [B, K, T, D]
        
        if self.ot_spread_mode == 'prior_mean':
            # Level 1: blend GT with the prior means
            spread_targets = (1.0 - beta) * gt_expanded + beta * mu
            
        elif self.ot_spread_mode == 'kinematic':
            # Level 2: GT plus noise scaled by the prior uncertainty
            if sigma.dim() == 3:  # [B, K, T]
                sigma_expanded = sigma.unsqueeze(-1).expand(-1, -1, -1, D)  # [B, K, T, D]
            else:  # [B, K]
                sigma_expanded = sigma.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T, D)
            
            noise = torch.randn_like(gt_expanded)
            spread_targets = gt_expanded + beta * sigma_expanded * noise
            
        elif self.ot_spread_mode == 'hybrid':
            # Level 3: blend prior means with kinematic noise
            displacement = mu - gt_expanded  # [B, K, T, D]
            disp_norm = torch.norm(displacement, dim=-1, keepdim=True).clamp_min(1e-6)
            direction = displacement / disp_norm  # Unit direction from GT toward prior mode
            
            if sigma.dim() == 3:
                sigma_expanded = sigma.unsqueeze(-1).expand(-1, -1, -1, D)
            else:
                sigma_expanded = sigma.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T, D)
            
            # Magnitude: clamp to sigma-scaled region
            magnitude = beta * sigma_expanded
            spread_targets = gt_expanded + magnitude * direction
        else:
            # Fallback to prior_mean
            spread_targets = (1.0 - beta) * gt_expanded + beta * mu
        
        # Clamp to valid range
        spread_targets = torch.clamp(spread_targets, self.clamp_min, self.clamp_max)
        
        return spread_targets

    def _ot_couple(self, x0: torch.Tensor, x1_spread: torch.Tensor) -> torch.Tensor:
        """Match each noise sample to a spread target with optimal transport. Both are [B, K, T, D]."""
        B, K, T, D = x0.shape
        
        # Compute pairwise cost: L2 distance between all noise-target pairs
        x0_flat = x0.reshape(B, K, T * D)          # [B, K, T*D]
        x1_flat = x1_spread.reshape(B, K, T * D)    # [B, K, T*D]
        
        # Pairwise squared distance: [B, K_noise, K_target]
        diff = x0_flat[:, :, None, :] - x1_flat[:, None, :, :]  # [B, K, K, T*D]
        cost = (diff ** 2).mean(dim=-1)  # [B, K, K]
        
        # Sinkhorn OT to get soft assignment
        P = self._sinkhorn_ot(cost, eps=self.ot_sinkhorn_eps, iters=self.ot_sinkhorn_iters)  # [B, K, K]
        
        # Weighted average of the targets
        x1_coupled = torch.einsum('bkj,bjtd->bktd', P, x1_spread)  # [B, K, T, D]
        
        return x1_coupled

    def _generate_ot_coupled_flow_targets(self, batch_dict: Dict, ot_flow_size: int) -> Dict:
        """Flow matching targets where each mode gets its own OT-matched target.

        Same output format as _generate_flow_targets.
        """
        if ot_flow_size <= 0:
            return {}
        
        gt = batch_dict['denoiser_dict']['gt_traj_normalized']
        B_total, T, D = gt.shape
        device = gt.device
        K = self.num_query
        
        # These samples come after the self-consistency samples in the batch
        consistency_size = B_total // self.consistency_every
        idx_start = consistency_size
        idx_end = idx_start + ot_flow_size
        x1 = gt[idx_start:idx_end]  # [ot_flow_size, T, D]
        
        prior_network = getattr(self, 'prior_network', None)
        current_epoch = getattr(self, 'current_epoch', 0)
        prior_warmup = getattr(self, 'prior_warmup_epochs', 2)
        detach_prior = getattr(self, 'prior_detach_from_cfm', False)
        prior_tau = getattr(self, 'prior_tau', 1.0)
        prior_sigma_min = getattr(self, 'prior_sigma_min', None)
        prior_sigma_max = getattr(self, 'prior_sigma_max', None)
        
        # Build mini_batch for prior sampling
        mini_batch = {
            'batch_sample_count': [ot_flow_size],
            'encoder_output': {},
            'denoiser_dict': {'gt_traj_normalized': x1},
        }
        
        if 'encoder_output' in batch_dict and 'center_objects_feature' in batch_dict['encoder_output']:
            context_full = batch_dict['encoder_output']['center_objects_feature']
            mini_batch['encoder_output']['center_objects_feature'] = context_full[idx_start:idx_end]
        
        use_prior = (
            prior_network is not None
            and 'center_objects_feature' in mini_batch['encoder_output']
            and current_epoch >= prior_warmup
        )
        
        if not use_prior:
            # Fallback to standard flow targets if prior is not available
            return self._generate_standard_flow_slice(x1, device, K, T, D, ot_flow_size)
        
        # Sample x0 from the prior
        with torch.no_grad():
            context = mini_batch['encoder_output']['center_objects_feature']
            epsilon = torch.randn(ot_flow_size, K, T, D, device=device)
            sample_result = prior_network.sample(
                context, epsilon=epsilon,
                detach_prior=True,  # Always detach for OT coupling
                tau=prior_tau,
                sigma_min=prior_sigma_min,
                sigma_max=prior_sigma_max,
            )
            if len(sample_result) == 5:
                x0_4d, mu, sigma, _, mixture_weights = sample_result
            else:
                x0_4d, mu, sigma, _ = sample_result
                mixture_weights = None
        
        x0_4d = x0_4d.detach()  # [ot_flow_size, K, T, D]
        mu = mu.detach()
        sigma = sigma.detach()
        
        # Spread targets from the prior
        spread_targets = self._generate_spread_targets(x1, mu, sigma, mixture_weights)  # [ot_flow_size, K, T, D]
        
        # Match each noise sample to a target
        x1_coupled = self._ot_couple(x0_4d, spread_targets)  # [ot_flow_size, K, T, D]
        
        # Flow matching targets per mode
        t = torch.rand(ot_flow_size, device=device)
        t_exp = t.view(-1, 1, 1, 1)  # [B, 1, 1, 1] for broadcasting with [B, K, T, D]
        
        x_t_4d = ps_interpolate(x0_4d, x1_coupled, t_exp, schedule=self.path_schedule)  # [B, K, T, D]

        # Per-mode velocity using path schedule
        v_target_4d = ps_vel_from_x1(x1_coupled, x_t_4d, t_exp, schedule=self.path_schedule)  # [B, K, T, D]
        
        # Log OT coupling stats (once)
        if not self._ot_reflow_logged and self.logger:
            with torch.no_grad():
                transport_dist = torch.norm(
                    x0_4d.reshape(ot_flow_size, K, -1) - x1_coupled.reshape(ot_flow_size, K, -1), 
                    dim=-1
                ).mean().item()
                naive_dist = torch.norm(
                    x0_4d.reshape(ot_flow_size, K, -1) - x1.unsqueeze(1).expand(-1, K, -1, -1).reshape(ot_flow_size, K, -1),
                    dim=-1
                ).mean().item()
                spread_div = torch.norm(
                    spread_targets[:, :, -1:, :].unsqueeze(2) - spread_targets[:, :, -1:, :].unsqueeze(1),
                    dim=-1
                ).mean().item()
                self.logger.info(f"OT Coupling stats: transport_dist={transport_dist:.3f}, "
                               f"naive_dist={naive_dist:.3f}, spread_diversity={spread_div:.3f}")
            self._ot_reflow_logged = True
        
        return {
            'consistency_mask': torch.zeros(ot_flow_size, dtype=torch.bool, device=device),
            'x_t': x_t_4d,
            'v_target': v_target_4d,
            't': t,
            'dt': torch.zeros(ot_flow_size, device=device),
            'gt_x1': x1,
            'ot_coupled_target': x1_coupled,  # Store for potential target loss
        }

    def _generate_standard_flow_slice(self, x1: torch.Tensor, device, K: int, T: int, D: int, 
                                       flow_size: int) -> Dict:
        """Generate standard (non-OT) flow targets for a slice. Fallback when prior unavailable."""
        x0 = torch.randn_like(x1)
        t = torch.rand(flow_size, device=device)
        t_exp = t.view(-1, 1, 1)
        x_t = ps_interpolate(x0, x1, t_exp, schedule=self.path_schedule)
        v_fm = ps_vel_from_x1(x1, x_t, t_exp, schedule=self.path_schedule)
        x_t_4d = x_t.unsqueeze(1).expand(-1, K, -1, -1)
        return {
            'consistency_mask': torch.zeros(flow_size, dtype=torch.bool, device=device),
            'x_t': x_t_4d,
            'v_target': v_fm.unsqueeze(1).expand(-1, K, -1, -1),
            't': t,
            'dt': torch.zeros(flow_size, device=device),
            'gt_x1': x1,
        }

    def _generate_reflow_targets(self, batch_dict: Dict, reflow_size: int, 
                                  model_forward_fn, ot_flow_size: int = 0) -> Dict:
        """Reflow targets: integrate the current model from x0 to x1, then train on the straight line between them."""
        if reflow_size <= 0:
            return {}
        
        gt = batch_dict['denoiser_dict']['gt_traj_normalized']
        B_total, T, D = gt.shape
        device = gt.device
        K = self.num_query
        
        # Reflow samples come after consistency + OT-coupled in the batch
        consistency_size = B_total // self.consistency_every
        idx_start = consistency_size + ot_flow_size
        idx_end = idx_start + reflow_size
        if idx_end > B_total:
            idx_end = B_total
            reflow_size = idx_end - idx_start
        if reflow_size <= 0:
            return {}
        
        gt_reflow = gt[idx_start:idx_end]  # [reflow_size, T, D]
        
        # Sample x0 from the prior
        prior_network = getattr(self, 'prior_network', None)
        current_epoch = getattr(self, 'current_epoch', 0)
        prior_warmup = getattr(self, 'prior_warmup_epochs', 2)
        prior_tau = getattr(self, 'prior_tau', 1.0)
        prior_sigma_min = getattr(self, 'prior_sigma_min', None)
        prior_sigma_max = getattr(self, 'prior_sigma_max', None)
        
        use_prior = (
            prior_network is not None
            and 'encoder_output' in batch_dict
            and 'center_objects_feature' in batch_dict['encoder_output']
            and current_epoch >= prior_warmup
        )
        
        if use_prior:
            with torch.no_grad():
                context = batch_dict['encoder_output']['center_objects_feature'][idx_start:idx_end]
                epsilon = torch.randn(reflow_size, K, T, D, device=device)
                sample_result = prior_network.sample(
                    context, epsilon=epsilon,
                    detach_prior=True, tau=prior_tau,
                    sigma_min=prior_sigma_min, sigma_max=prior_sigma_max,
                )
                if len(sample_result) == 5:
                    x0_4d, _, _, _, _ = sample_result
                else:
                    x0_4d, _, _, _ = sample_result
                x0_4d = x0_4d.detach()  # [reflow_size, K, T, D]
        else:
            x0_4d = torch.randn(reflow_size, K, T, D, device=device)
        
        # Integrate the teacher to get x1
        mini_batch = self._prepare_model_batch(batch_dict, reflow_size)
        
        # Slice encoder output for this sub-batch
        if 'encoder_output' in batch_dict:
            mini_batch['encoder_output'] = {}
            for k, v in batch_dict['encoder_output'].items():
                if isinstance(v, torch.Tensor) and v.shape[0] >= idx_end:
                    mini_batch['encoder_output'][k] = v[idx_start:idx_end]
                else:
                    mini_batch['encoder_output'][k] = v
        
        if 'input_dict' in batch_dict:
            mini_batch['input_dict'] = {}
            for k, v in batch_dict['input_dict'].items():
                if isinstance(v, torch.Tensor) and v.shape[0] >= idx_end:
                    mini_batch['input_dict'][k] = v[idx_start:idx_end]
                elif isinstance(v, (list, np.ndarray)) and len(v) >= idx_end:
                    mini_batch['input_dict'][k] = v[idx_start:idx_end]
                else:
                    mini_batch['input_dict'][k] = v
        
        mini_batch['batch_sample_count'] = [reflow_size]
        mini_batch['denoiser_dict'] = {
            'gt_traj_normalized': gt_reflow,
            'gt_traj_metric': batch_dict['denoiser_dict']['gt_traj_metric'][idx_start:idx_end],
            'gt_traj_mask': batch_dict['denoiser_dict']['gt_traj_mask'][idx_start:idx_end],
        }
        
        # Run multi-step ODE with teacher (no grad) using Euler integration
        teacher_steps = self.reflow_teacher_steps
        x_curr = x0_4d.clone()  # [reflow_size, K, T, D]
        t_curr = 0.0
        
        with torch.no_grad():
            for step_idx in range(teacher_steps):
                remaining_steps = teacher_steps - step_idx
                is_last = (step_idx == teacher_steps - 1)
                dt_step = (1.0 - t_curr) / remaining_steps
                
                t_tensor = torch.full((reflow_size,), t_curr, device=device)
                dt_tensor = torch.full((reflow_size,), dt_step, device=device)
                
                # Prepare mini_batch for this step
                mini_batch['denoiser_dict'].update({
                    'denoiser_t': t_tensor,
                    'denoiser_x': x_curr,
                    'denoiser_gt_vel': torch.zeros_like(x_curr),
                    'denoiser_target': x_curr,
                    'denoiser_l_weight': torch.ones_like(t_tensor),
                    'denoiser_dt': torch.zeros_like(dt_tensor),  # Model sees dt=0 (matches training)
                    'last_step': torch.full((reflow_size,), is_last, dtype=torch.bool, device=device),
                })
                
                # Run teacher model
                step_batch = model_forward_fn(mini_batch)
                
                if 'denoiser_output_ctc_1' in step_batch:
                    x1_pred_step = step_batch['denoiser_output_ctc_1']['denoised_x']
                elif 'denoiser_output' in step_batch:
                    x1_pred_step = step_batch['denoiser_output']['denoised_x']
                else:
                    # Fallback: return standard flow if model output not found
                    return self._generate_standard_flow_slice(gt_reflow, device, K, T, D, reflow_size)
                
                if is_last:
                    x_curr = x1_pred_step
                else:
                    # Euler integration using path schedule
                    t_step = torch.full_like(x_curr[..., :1, :1], t_curr)  # broadcast-friendly
                    dt_step_t = torch.full_like(t_step, dt_step)
                    x_curr = ps_euler_step(x_curr, x1_pred_step, t_step, dt_step_t, schedule=self.path_schedule)
                    x_curr = torch.clamp(x_curr, self.clamp_min, self.clamp_max)
                
                t_curr = min(t_curr + dt_step, 1.0 - 1e-6)
        
        x1_pred = x_curr.detach()  # [reflow_size, K, T, D]
        
        # Straight-line flow targets
        t = torch.rand(reflow_size, device=device)
        t_exp = t.view(-1, 1, 1, 1)
        
        # Interpolate between (x0, x1_pred) using path schedule
        x_t_4d = ps_interpolate(x0_4d, x1_pred, t_exp, schedule=self.path_schedule)  # [B, K, T, D]

        # FM velocity target at time t
        v_reflow = ps_vel_from_x1(x1_pred, x_t_4d, t_exp, schedule=self.path_schedule)  # [B, K, T, D]
        
        # Clamp for stability
        v_reflow = torch.clamp(v_reflow, self.clamp_min * 2, self.clamp_max * 2)
        
        return {
            'consistency_mask': torch.zeros(reflow_size, dtype=torch.bool, device=device),
            'x_t': x_t_4d,
            'v_target': v_reflow,
            't': t,
            'dt': torch.zeros(reflow_size, device=device),
            'gt_x1': gt_reflow,
            'reflow_x1_pred': x1_pred,  # Store for logging
        }

    def _generate_mixed_targets_full_batch(self, batch_dict: Dict, consistency_size: int, flow_size: int, model_forward_fn) -> Dict:
        """Split the batch into self-consistency, OT-coupled, reflow and standard flow samples."""
        device = batch_dict['denoiser_dict']['gt_traj_normalized'].device
        
        # Batch split sizes
        ot_reflow_active = (self.ot_reflow_enable and self._get_ot_reflow_progress() > 0)
        progress = self._get_ot_reflow_progress() if ot_reflow_active else 0.0
        
        ot_flow_size = 0
        reflow_size = 0
        standard_flow_size = flow_size
        
        if ot_reflow_active:
            remaining = flow_size  # Everything that's not consistency
            
            # Reflow portion (ramped in)
            if self.reflow_enable and self.current_epoch >= self.reflow_warmup_epochs:
                reflow_size = int(remaining * self.reflow_fraction * progress)
                reflow_size = max(0, min(reflow_size, remaining - 1))
            
            # OT-coupled flow portion (rest minus standard flow)
            if self.ot_coupling_enable:
                ot_flow_size = int((remaining - reflow_size) * self.ot_coupling_fraction * progress)
                ot_flow_size = max(0, min(ot_flow_size, remaining - reflow_size))
            
            standard_flow_size = remaining - ot_flow_size - reflow_size
            standard_flow_size = max(0, standard_flow_size)
        # Generate each target type
        boot = self._generate_self_teacher_targets(batch_dict, consistency_size, model_forward_fn)
        
        ot_flow = {}
        if ot_flow_size > 0:
            ot_flow = self._generate_ot_coupled_flow_targets(batch_dict, ot_flow_size)
        
        reflow = {}
        if reflow_size > 0:
            reflow = self._generate_reflow_targets(batch_dict, reflow_size, model_forward_fn, ot_flow_size=ot_flow_size)
        
        # Standard flow uses the remaining samples at the end of the batch
        flow = {}
        if standard_flow_size > 0:
            # _generate_flow_targets reads from the end of the batch
            flow = self._generate_flow_targets(batch_dict, standard_flow_size)
        
        # Merge all parts
        parts = []
        if boot:
            parts.append(boot)
        if ot_flow:
            parts.append(ot_flow)
        if reflow:
            parts.append(reflow)
        if flow:
            parts.append(flow)
        
        if not parts:
            return {}
        
        x_t = torch.cat([p['x_t'] for p in parts], 0)
        v_target = torch.cat([p['v_target'] for p in parts], 0)
        t = torch.cat([p['t'] for p in parts], 0)
        d = torch.cat([p['dt'] for p in parts], 0)
        mask = torch.cat([p['consistency_mask'] for p in parts], 0)
        gt_x1 = torch.cat([p['gt_x1'] for p in parts], 0)
        
        B, T, D = gt_x1.shape
        K = self.num_query
        
        targets_list = []
        for p in parts:
            if 'x_consistency_target' in p:
                targets_list.append(p['x_consistency_target'])
            elif 'ot_coupled_target' in p:
                # OT-coupled targets are already [B, K, T, D]
                targets_list.append(p['ot_coupled_target'])
            elif 'reflow_x1_pred' in p:
                # Reflow targets are already [B, K, T, D]
                targets_list.append(p['reflow_x1_pred'])
            else:
                targets_list.append(p['gt_x1'].unsqueeze(1).expand(-1, K, -1, -1))
        
        target_data = torch.cat(targets_list, 0)
        
        # Build OT-Reflow mask for logging
        ot_reflow_mask = torch.zeros(x_t.shape[0], dtype=torch.int8, device=device)
        # 0 = standard flow, 1 = consistency, 2 = OT-coupled, 3 = reflow
        offset = 0
        if boot:
            ot_reflow_mask[offset:offset + consistency_size] = 1
            offset += consistency_size
        if ot_flow:
            ot_reflow_mask[offset:offset + ot_flow_size] = 2
            offset += ot_flow_size
        if reflow:
            ot_reflow_mask[offset:offset + reflow_size] = 3
            offset += reflow_size
        # Remaining = 0 (standard flow)
        
        return {
            'denoiser_x': x_t,
            'denoiser_t': t,
            'denoiser_dt': d,
            'denoiser_target': target_data,
            'denoiser_gt_vel': v_target,
            'denoiser_l_weight': torch.ones_like(t),
            'consistency_mask': mask,
            'gt_x1': gt_x1,
            'ot_reflow_mask': ot_reflow_mask,
        }