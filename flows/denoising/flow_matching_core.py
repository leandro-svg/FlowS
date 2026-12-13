# Copyright (c) 2025-present, Leandro Di Bella.
# Copyright (c) 2025-present, Qi Yan.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch
from typing import Optional, Any

from .utils import ModelPrediction, pad_t_like_x
from .path_schedule import interpolate, vel_from_x1


def clamp_t_dt(t, dt=None):
   
    t_clamped = t.clamp(0.0, 1.0 - 1e-20)
    den = (1.0 - t_clamped).clamp_min(1e-10)
    
    if dt is None:
        return t_clamped, None, den, None
    dt_clamped = torch.minimum(dt, 1.0 - t_clamped)
    alpha = (dt_clamped / den).clamp_max(1.0)
    return t_clamped, dt_clamped, den, alpha


class FlowMatchingCore:
    """Core flow matching functionality and sampling methods."""
    
    def __init__(self, model, model_cfg, objective='pred_data',
                 t_schedule='uniform', sampling_timesteps=50,
                 tied_noise=True, ctc_loss=False, logger=None,
                 use_fm_velocity_head=False,
                 path_schedule='linear'):
        self.model = model
        self.model_cfg = model_cfg
        self.objective = objective
        self.t_schedule = t_schedule
        self.sampling_timesteps = sampling_timesteps
        self.tied_noise = tied_noise
        self.ctc_loss = ctc_loss
        self.logger = logger
        self.use_fm_velocity_head = use_fm_velocity_head  # Option B: Use learned FM velocity
        self.path_schedule = path_schedule  # 'linear' or 'cosine' — controls interpolation curvature
        
        # Model parameters
        self.traj_future_frames = model_cfg.DMT.NUM_FUTURE_FRAMES
        self.traj_waypoint_dim = 2
        self.num_query = model_cfg.DMT.NUM_QUERY
        
        # Validation
        assert objective in {'pred_data', 'pred_vel'}, 'objective must be either pred_data or pred_vel'
        assert t_schedule in {'uniform', 'log_normal'}, 't_schedule must be either uniform or log_normal'

    
    @property
    def device(self):
        return next(self.model.parameters()).device
    
    # Core Flow Matching Methods
    
    def fwd_sample_t(self, x0, x1, t):
        """Sample x_t at time t and compute the velocity target."""
        t = pad_t_like_x(t, x0)
        xt = interpolate(x0, x1, t, schedule=self.path_schedule)
        ut = vel_from_x1(x1, xt, t, schedule=self.path_schedule)
        return xt, ut

    def get_time_steps(self, batch_size, flag_t_is_0=False):
        """Generate time steps for training."""
        if flag_t_is_0:
            return torch.zeros(batch_size, device=self.device)
        
        if self.t_schedule == 'uniform':
            return torch.rand(batch_size, device=self.device)
        elif self.t_schedule == 'log_normal':
            # Log-normal schedule for better sampling at endpoints
            normal_samples = torch.randn(batch_size, device=self.device)
            return torch.sigmoid(normal_samples)


    @staticmethod
    def _cfg_get(cfg: Optional[Any], key: str, default=None):
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)
    
    def get_noise(self, x_data, specify_noise=None, batch_dict=None, prior_network=None,
                  current_epoch=0, prior_warmup_epochs=2, detach_prior=False,
                  prior_tau=1.0, prior_sigma_min=None, prior_sigma_max=None):
        """Base sample x0 [B, K, T, 2]: from the learned prior if available, otherwise Gaussian noise."""
        if specify_noise is not None:
            return specify_noise

        use_prior = (
            prior_network is not None
            and batch_dict is not None
            and 'center_objects_feature' in batch_dict.get('encoder_output', {})
            and current_epoch >= prior_warmup_epochs
        )

        if use_prior:
            context = batch_dict['encoder_output']['center_objects_feature']  # [B, D]
            epsilon = torch.randn(context.shape[0], self.num_query, self.traj_future_frames, 2,
                                  device=context.device)

            with torch.set_grad_enabled(torch.is_grad_enabled() and not detach_prior):
                Y_0, _, _, _, _ = prior_network.sample(
                    context,
                    epsilon=epsilon,
                    detach_prior=detach_prior,
                    tau=prior_tau,
                    sigma_min=prior_sigma_min,
                    sigma_max=prior_sigma_max,
                )
            return Y_0

        x_data_k = x_data.unsqueeze(1).expand(-1, self.num_query, -1, -1)
        if self.tied_noise:
            return torch.randn_like(x_data_k[:, 0:1]).expand_as(x_data_k)
        return torch.randn_like(x_data_k)

    def get_loss_input(self, batch, flag_t_is_0=False, specify_noise=None, specify_pseudo_data=None, consistency_targets=None,
                       prior_network=None, current_epoch=0, prior_warmup_epochs=2, detach_prior=False,
                       prior_tau=1.0, prior_sigma_min=None, prior_sigma_max=None):
        """Training targets: consistency_targets if given, otherwise standard flow matching with d = 0."""
        if consistency_targets is not None and 'denoiser_x' in consistency_targets:
            # Mixed targets prepared by DisplacementField, including samples with d > 0
            t = consistency_targets['denoiser_t'].to(self.device)
            x_t = consistency_targets['denoiser_x'].to(self.device)
            u_t = consistency_targets['denoiser_gt_vel'].to(self.device)
            target = consistency_targets['denoiser_target'].to(self.device)
            l_weight = consistency_targets['denoiser_l_weight'].to(self.device)
            dt = consistency_targets.get('denoiser_dt', torch.zeros_like(t)).to(self.device)
            noise = consistency_targets.get('noise', None)
            
            return t, x_t, u_t, target, noise, l_weight, dt
        
        batch_size = sum(batch['batch_sample_count'])
        
        t = self.get_time_steps(batch_size, flag_t_is_0)
        assert t.min() >= 0 and t.max() <= 1

        
        x_data = batch['denoiser_dict']['gt_traj_normalized'].to(self.device)
        noise = self.get_noise(x_data, specify_noise, batch, prior_network, current_epoch, prior_warmup_epochs, detach_prior,
                              prior_tau, prior_sigma_min, prior_sigma_max)
        x_data_k = x_data.unsqueeze(1).expand(-1, self.num_query, -1, -1)
        
        if specify_pseudo_data is not None:
            # Second pass: x_t comes from the prediction, the velocity still points to the ground truth
            x_t, _ = self.fwd_sample_t(x0=noise, x1=specify_pseudo_data, t=t)
            _, u_t = self.fwd_sample_t(x0=noise, x1=x_data_k, t=t)  # velocity toward GT
        else:
            x_t, u_t = self.fwd_sample_t(x0=noise, x1=x_data_k, t=t)
        
        target = x_data_k if self.objective == 'pred_data' else u_t
        l_weight = torch.ones_like(t)

        dt = torch.zeros_like(t)
        return t, x_t, u_t, target, noise, l_weight, dt
    
    def model_predictions(self, x, t, batch_dict, last_step, dt=None):
        """Model predictions: velocity for 'pred_vel', endpoint x1 for 'pred_data'."""
        if dt is None:
            dt = torch.zeros_like(t)

        adjusted_t = t.clamp(0.0, 1.0 - 1e-8)
        
        
        batch_dict['denoiser_dict'].update({
            'denoiser_t': adjusted_t,  
            'denoiser_t_raw': t,        
            'denoiser_x': x,
            'denoiser_dt': dt,
            'last_step': last_step,
        })
        
        batch_dict = self.model(batch_dict)
        denoiser_output = batch_dict['denoiser_output']
        x1_pred = denoiser_output['denoised_x']      # normalized positions (x1)
        denoised_cls = denoiser_output['denoised_cls']
        
        assert x1_pred.shape == x.shape, f"FM shapes: pred={x1_pred.shape}, xt={x.shape}"

        # Use learned FM velocity head if enabled, otherwise derive from x1
        use_fm_velocity_head = getattr(self, 'use_fm_velocity_head', False)
        
        if use_fm_velocity_head and 'denoised_vel' in denoiser_output:
            # Use the velocity head trained on FM velocity target u_t
            pred_vel = denoiser_output['denoised_vel']  # [B, K, T, 2] - FM velocity u_t
            pred_data = x1_pred  # Still use x1 for metrics
        else:
            # Derive the velocity from the predicted x1
            pred_vel = vel_from_x1(x1_pred, x, pad_t_like_x(adjusted_t, x), schedule=self.path_schedule)
            pred_data = x1_pred

        return ModelPrediction(pred_vel, pred_data, denoised_cls)
    
    def displacement_sample(self, batch_dict, displacement_field, num_steps=1):
        return displacement_field.displacement_sample(
            batch_dict, 
            num_steps=num_steps, 
            model=self.model,
            model_pred_fn=self.model_predictions
        )
    
    def forward_ctc_loss(self, batch_dict, disp_dict, wb_dict, get_loss_input_fn, update_denoiser_dict_fn,
                         consistency_targets=None):
        """Training loss in up to three passes.

        Stage 1: prediction from the anchor at t = 0.
        Stage 2 (half of the time): prediction from a point on the path to the stage 1 output.
        Stage 3 (if ENABLE_CONSISTENCY_LOSS=1, set by train.sh): self-consistency targets.
        """
        # Stage 1: t=0 anchor
        t, x_t, u_t, target, noise, l_weight, dt = get_loss_input_fn(batch_dict, flag_t_is_0=True)
        update_denoiser_dict_fn(batch_dict, t, x_t, u_t, target, l_weight, dt, key='denoiser_dict_ctc_1')
        ctc_1_loss_reg, ctc_1_loss_cls, batch_dict = self.model(batch_dict, disp_dict, wb_dict)
        random_val = torch.rand(1).item()

        try:
            if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
                random_val_tensor = torch.tensor(random_val).to(self.device)
                torch.distributed.broadcast(random_val_tensor, src=0)
                random_val = random_val_tensor.item()
        except ImportError:
            pass

        flag_second_round = random_val < 0.5

        # Stage 2: pseudo-data pass
        if flag_second_round:
            data_pred = batch_dict['denoiser_output_ctc_1']['denoised_x'].detach()
            t, x_t, u_t, target, noise, l_weight, dt = get_loss_input_fn(
                batch_dict, specify_noise=noise, specify_pseudo_data=data_pred)
            update_denoiser_dict_fn(batch_dict, t, x_t, u_t, target, l_weight, dt, key='denoiser_dict_ctc_2')
            ctc_2_loss_reg, ctc_2_loss_cls, batch_dict = self.model(batch_dict, disp_dict, wb_dict)
        else:
            ctc_2_loss_reg = torch.tensor(0.0, device=self.device, requires_grad=True)
            ctc_2_loss_cls = torch.tensor(0.0, device=self.device, requires_grad=True)

        # Stage 3: self-consistency pass (env-gated, additive)
        enable_sc_in_ctc = os.environ.get('ENABLE_CONSISTENCY_LOSS', '0') == '1'
        sc_loss_reg = torch.tensor(0.0, device=self.device, requires_grad=True)
        sc_loss_cls = torch.tensor(0.0, device=self.device, requires_grad=True)
        sc_fired = False

        if enable_sc_in_ctc and consistency_targets is not None and 'denoiser_x' in consistency_targets:
            # Independent broadcast: all ranks agree on whether to run the 3rd graph.
            sc_random = torch.rand(1).item()
            try:
                if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
                    sc_random_tensor = torch.tensor(sc_random).to(self.device)
                    torch.distributed.broadcast(sc_random_tensor, src=0)
                    sc_random = sc_random_tensor.item()
            except Exception:
                pass
            sc_gate = sc_random < float(os.environ.get('CONSISTENCY_LOSS_PROB', '0.5'))

            if sc_gate:
                # get_ctc_data selects the stage by key, so remove the earlier ones (keep encoder_output)
                batch_dict.pop('denoiser_dict_ctc_1', None)
                batch_dict.pop('denoiser_dict_ctc_2', None)
                batch_dict.pop('denoiser_output_ctc_1', None)
                batch_dict.pop('denoiser_output_ctc_2', None)

                # The consistency targets take precedence over the other arguments
                t3, x_t3, u_t3, target3, noise3, l_weight3, dt3 = get_loss_input_fn(
                    batch_dict, consistency_targets=consistency_targets)
                update_denoiser_dict_fn(batch_dict, t3, x_t3, u_t3, target3, l_weight3, dt3,
                                        key='denoiser_dict_ctc_1')
                # Mark which samples are self-consistency samples
                if 'consistency_mask' in consistency_targets:
                    bm = consistency_targets['consistency_mask']
                    if isinstance(bm, torch.Tensor):
                        batch_dict['denoiser_dict_ctc_1']['consistency_mask'] = bm.to(self.device)

                # Stage 3 trains only the FM velocity head; the other heads learn from the ground truth
                batch_dict['stage3_loss_weight_override'] = {
                    'reg': 0.0, 'reg_gmm': 0.0,
                    'vel': 0.0, 'reg_vel': 0.0,
                    'cls': 0.0, 'pl': 0.0, 'topo': 0.0,
                    'consistency': 1.0,  # neutralize 2x upweight (keep fm_vel magnitude stable)
                    # 'fm_vel' is left out on purpose: it keeps its configured weight
                }
                # Reuse the encoder output of stage 1
                batch_dict['skip_ctc_check'] = True
                batch_dict['displacement_stage_active'] = True

                try:
                    sc_loss_reg, sc_loss_cls, batch_dict = self.model(batch_dict, disp_dict, wb_dict)
                    sc_fired = True
                finally:
                    # Always clear so next iteration's Stages 1/2 see clean state.
                    batch_dict.pop('stage3_loss_weight_override', None)
                    batch_dict.pop('skip_ctc_check', None)
                    batch_dict.pop('displacement_stage_active', None)

        # Sum (default 1.0 → 0.25 since D1 eliminates the 7-20x magnitude gap)
        sc_scalar = float(os.environ.get('CONSISTENCY_LOSS_WEIGHT', '0.25'))
        total_loss_reg = ctc_1_loss_reg + ctc_2_loss_reg + sc_scalar * sc_loss_reg
        total_loss_cls = ctc_1_loss_cls + ctc_2_loss_cls + sc_scalar * sc_loss_cls

        # Log whether stage 3 ran
        if sc_fired and wb_dict is not None:
            wb_dict['ctc_stage3_sc_loss_reg'] = sc_loss_reg.detach().item()
            wb_dict['ctc_stage3_sc_loss_cls'] = sc_loss_cls.detach().item()
            wb_dict['ctc_stage3_fired'] = 1.0
            try:
                wb_dict['ctc_stage3_t_mean'] = float(t3.mean().item())
                wb_dict['ctc_stage3_dt_mean'] = float(dt3.mean().item())
            except Exception:
                pass

        return total_loss_reg, total_loss_cls, batch_dict
    
    def forward_standard_loss(self, batch_dict, disp_dict, wb_dict, get_loss_input_fn, update_denoiser_dict_fn, consistency_targets=None):
        """Forward pass with standard loss."""
        t, x_t, u_t, target, noise, l_weight, dt = get_loss_input_fn(batch_dict, consistency_targets=consistency_targets)
        update_denoiser_dict_fn(batch_dict, t, x_t, u_t, target, l_weight, dt)
        
        loss_reg, loss_cls, batch_dict = self.model(batch_dict, disp_dict, wb_dict)
        
        return loss_reg, loss_cls, batch_dict
