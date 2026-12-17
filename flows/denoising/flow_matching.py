# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import nn

from flows.utils.denoising_data_rescale import shift_data_to_denormalize, shift_data_to_normalize
from flows.utils import motion_utils
from flows.utils.coverage_selection import STEPS, select_by_coverage

from .flow_matching_core import FlowMatchingCore
from .displacement_field import DisplacementField


class FlowMatcher(nn.Module):
   
    @staticmethod
    def _apply_score_fn(logits, batch_dict):
        """Turn logits into probabilities (softmax by default, sigmoid if batch_dict['use_sigmoid_scores'])."""
        temp = batch_dict.get('score_temperature', None)
        if temp is not None and float(temp) != 1.0:
            logits = logits / float(temp)
        if batch_dict.get('use_sigmoid_scores', False):
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=1)

    @staticmethod
    def _joint_collision_rerank(trajs, scores, batch_sample_count,
                                min_dist=1.5, weight=0.3):
        """Lower the score of modes in which agents of the same scene collide.

        trajs [B, K, T, 2+], scores [B, K]; batch_sample_count lists the agents per scene.
        """
        if batch_sample_count is None or weight <= 0.0:
            return scores
        B, K = scores.shape
        if sum(batch_sample_count) != B or max(batch_sample_count) > 16:
            return scores
        device = scores.device
        penalty = scores.new_zeros(B, K)
        start = 0
        for n in batch_sample_count:
            if n <= 1:
                start += n
                continue
            end = start + n
            pts = trajs[start:end, :, :, :2]          # [n, K, T, 2]
            n_, K_, T, _ = pts.shape
            # Pairwise per-mode distances over time: [n, n, K, T]
            diff = pts.unsqueeze(0) - pts.unsqueeze(1)
            dist = diff.norm(dim=-1)
            off_diag = (1.0 - torch.eye(n_, device=device, dtype=dist.dtype)).view(n_, n_, 1, 1)
            overlap = (torch.relu(min_dist - dist) ** 2) * off_diag          # [n, n, K, T]
            # Mean overlap per agent per mode (excluding self).
            denom = max(1, (n_ - 1)) * T
            per_agent_mode = overlap.sum(dim=(1, 3)) / denom                 # [n, K]
            penalty[start:end] = per_agent_mode
            start = end
        return scores - weight * penalty

    @staticmethod
    def _cfg_get(cfg, key, default=None):
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)
    
    def __init__(
        self,
        model,
        *,
        logger=None,
        data_rescale='linear',
        model_cfg=None,
        sampling_timesteps=None,
        objective='pred_data',
        t_schedule='uniform',
        use_displacement_field=False,
        displacement_warmup_epochs=5,
        consistency_every=8,
    ):
        super().__init__()
        self.current_epoch = 0
        
        self.logger = logger
        self.data_rescale = data_rescale
        self.model_cfg = model_cfg
        self.model = model
        self._profiling_enabled = False  
        self._forward_calls = 0
        
        fm_cfg = self._cfg_get(model_cfg.DENOISING, 'FM', {})
        
        use_fm_velocity_head = FlowMatchingCore._cfg_get(fm_cfg, 'USE_FM_VELOCITY_HEAD', False)
        path_schedule = FlowMatchingCore._cfg_get(fm_cfg, 'PATH_SCHEDULE', 'linear')

        self.flow_core = FlowMatchingCore(
            model=model,
            model_cfg=model_cfg,
            objective=objective,
            t_schedule=t_schedule,
            sampling_timesteps=sampling_timesteps or 50,
            tied_noise=model_cfg.DENOISING.TIED_NOISE,
            ctc_loss=model_cfg.DENOISING.CTC_LOSS,
            logger=logger,
            use_fm_velocity_head=use_fm_velocity_head,
            path_schedule=path_schedule,
        )

        
        self.displacement_field = None
        if use_displacement_field:
            self.displacement_field = DisplacementField(
                model_cfg=model_cfg,
                fm_cfg=fm_cfg,  # Pass FM config for prior network settings
                num_query=model_cfg.DMT.NUM_QUERY,
                traj_future_frames=model_cfg.DMT.NUM_FUTURE_FRAMES,
                traj_waypoint_dim=2,
                consistency_every=consistency_every,
                warmup_epochs=displacement_warmup_epochs,
                denoise_timesteps=sampling_timesteps or 50,
                objective=objective,
                logger=logger,
            )

        self.use_displacement_field = use_displacement_field and self.displacement_field is not None
        self.current_epoch = 0

        if logger:
            self._log_initialization_summary()
    
    def _log_initialization_summary(self):
        
        param_info = self.get_total_parameters()
        for component, count in param_info.items():
            self.logger.info(f"Parameters in {component}: {count:,}")

    
    @property
    def device(self):
        return self.flow_core.device
    
    @property
    def sampling_timesteps(self):
        """For backward compatibility with code that accesses this property directly."""
        return self.flow_core.sampling_timesteps
    
    def to(self, device):
        """Override to() to ensure all components are moved to the same device."""
        super().to(device)
        
        # The prior is not an nn.Module child, so move it explicitly
        if self.displacement_field and hasattr(self.displacement_field, 'prior_network') and self.displacement_field.prior_network is not None:
            self.displacement_field.prior_network = self.displacement_field.prior_network.to(device)
        
        return self
    
    def set_epoch(self, epoch: int):
        """Set current training epoch for all components."""
        self.current_epoch = epoch
        
        if self.displacement_field:
            self.displacement_field.set_epoch(epoch)
    
    def enable_inference_profiling(self):
        self._profiling_enabled = True

    def disable_inference_profiling(self):
        self._profiling_enabled = False

    def reset_forward_call_counter(self):
        self._forward_calls = 0

    def get_forward_call_counter(self):
        return self._forward_calls
    
    def get_loss_input(self, batch, flag_t_is_0=False, specify_noise=None, specify_pseudo_data=None, consistency_targets=None):
        """Build (t, x_t, u_t, target, noise, l_weight, dt) for one training pass."""
        prior_kwargs = {}
        ts = self.displacement_field
        if ts is not None:
            prior_kwargs = dict(
                prior_network=ts.prior_network,
                prior_warmup_epochs=ts.prior_warmup_epochs,
                detach_prior=getattr(ts, 'prior_detach_from_cfm', False),
                prior_tau=getattr(ts, 'prior_tau', 1.0),
                prior_sigma_min=getattr(ts, 'prior_sigma_min', None),
                prior_sigma_max=getattr(ts, 'prior_sigma_max', None),
            )

        return self.flow_core.get_loss_input(
            batch,
            flag_t_is_0=flag_t_is_0,
            specify_noise=specify_noise,
            specify_pseudo_data=specify_pseudo_data,
            consistency_targets=consistency_targets,
            current_epoch=self.current_epoch,
            **prior_kwargs,
        )

    def _update_denoiser_dict(self, batch_dict, t, x_t, u_t, target, l_weight, dt=None, key='denoiser_dict'):
        # Ensure gt_traj_normalized is included for FM velocity loss
        update_data = {
            'denoiser_t': t,
            'denoiser_x': x_t,
            'denoiser_gt_vel': u_t,
            'denoiser_target': target,
            'denoiser_l_weight': l_weight,
            'denoiser_dt': dt if dt is not None else torch.zeros_like(t),
        }
        
        # For CTC dicts (ctc_1, ctc_2), copy GT trajectory data from main denoiser_dict
        if key != 'denoiser_dict' and 'denoiser_dict' in batch_dict:
            if 'gt_traj_normalized' in batch_dict['denoiser_dict']:
                update_data['gt_traj_normalized'] = batch_dict['denoiser_dict']['gt_traj_normalized']
            if 'gt_traj_metric' in batch_dict['denoiser_dict']:
                update_data['gt_traj_metric'] = batch_dict['denoiser_dict']['gt_traj_metric']
            if 'gt_traj_mask' in batch_dict['denoiser_dict']:
                update_data['gt_traj_mask'] = batch_dict['denoiser_dict']['gt_traj_mask']
            # Create new dict for CTC
            batch_dict[key] = update_data
        else:
            # Standard denoiser_dict - just update in place
            batch_dict[key].update(update_data)
    
    def model_predictions(self, x, t, batch_dict, last_step, dt=None):
        if dt is None:
            dt = torch.zeros_like(t)
        batch_dict['denoiser_dict']['denoiser_dt'] = dt
        if self._profiling_enabled:
            self._forward_calls += 1
        return self.flow_core.model_predictions(x, t, batch_dict, last_step)
    
    def _compute_component_losses(self, batch_dict):
        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        loss_dict = {}
        
        if self.use_displacement_field and self.displacement_field:
            try:
                displacement_losses = self.displacement_field.compute_displacement_losses(batch_dict)
                
                if displacement_losses:
                    for loss_name, loss_value in displacement_losses.items():
                        if isinstance(loss_value, torch.Tensor):
                            loss_dict[f'displacement_{loss_name}'] = loss_value.item()
                        else:
                            loss_dict[f'displacement_{loss_name}'] = loss_value
                        
                        if self.logger and not hasattr(self, '_displacement_loss_logged'):
                            self.logger.info(f"Displacement field {loss_name}: {loss_value}")
                            self._displacement_loss_logged = True
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Displacement field loss computation failed: {e}")
            
            # Compute learned prior loss
            try:
                prior_losses = self.displacement_field.compute_prior_loss(batch_dict)
                
                if prior_losses and 'loss_prior_total' in prior_losses:
                    # Add to total loss
                    total_loss = total_loss + prior_losses['loss_prior_total']
                    
                    # Log all prior losses and stats
                    for loss_name, loss_value in prior_losses.items():
                        if isinstance(loss_value, torch.Tensor):
                            loss_dict[loss_name] = loss_value.item()
                        else:
                            loss_dict[loss_name] = loss_value
                        
                        if self.logger and not hasattr(self, '_prior_loss_logged'):
                            self.logger.info(f"Prior {loss_name}: {loss_value}")
                    
                    if not hasattr(self, '_prior_loss_logged'):
                        self._prior_loss_logged = True
                        
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Prior loss computation failed: {e}")
        
        return total_loss, loss_dict
    
    
    def forward(self, batch_dict, disp_dict=None, wb_dict=None, flag_sample=False):
        """Main forward function for flow matching module."""
        if flag_sample:
            return self._forward_sampling(batch_dict)
        
        # Run encoder FIRST so encoder_output is available for prior network sampling
        if 'encoder_output' not in batch_dict:
            with torch.no_grad():
                # Run encoder in eval mode to populate encoder_output
                original_training = self.model.training
                self.model.eval()
                # Call just the encoder part (context_encoder)
                if hasattr(self.model, 'context_encoder'):
                    batch_dict = self.model.context_encoder(batch_dict)
                self.model.train() if original_training else self.model.eval()

        consistency_targets = None
        if (self.use_displacement_field and self.displacement_field and 
            not getattr(batch_dict, 'flag_t_is_0', False)):
            def model_forward_fn(batch_dict):
                original_training = self.model.training
                try:
                    self.model.eval()
                    with torch.no_grad():
                        temp_disp_dict = {}
                        temp_wb_dict = {}
                        result = self.model(batch_dict, disp_dict=temp_disp_dict, wb_dict=temp_wb_dict)
                        return result
                finally:
                    if original_training:
                        self.model.train()
            
            displacement_batch = self.displacement_field.generate_consistency_targets(batch_dict, model_forward_fn)
            
            if 'denoiser_dict' in displacement_batch and 'denoiser_t' in displacement_batch['denoiser_dict']:
                if 'encoder_output' in displacement_batch:
                    batch_dict['encoder_output'] = displacement_batch['encoder_output']
                if 'input_dict' in displacement_batch:
                    batch_dict['input_dict'] = displacement_batch['input_dict']
                if 'batch_sample_count' in displacement_batch:
                    batch_dict['batch_sample_count'] = displacement_batch['batch_sample_count']
                
                consistency_targets = displacement_batch['denoiser_dict']
        
        # Initialize denoiser_dict with GT data if not present (needed for CTC loss)
        if 'denoiser_dict' not in batch_dict or 'gt_traj_normalized' not in batch_dict.get('denoiser_dict', {}):
            center_gt_trajs = batch_dict['input_dict']['center_gt_trajs']  # [B, T, 4] - positions + velocity
            gt_traj_metric = center_gt_trajs[:, :, :2]  # [B, T, 2] - positions only
            gt_traj_normalized = shift_data_to_normalize(gt_traj_metric, None, self.data_rescale)
            batch_dict['denoiser_dict'] = {
                'gt_traj_normalized': gt_traj_normalized,
                'gt_traj_metric': gt_traj_metric,
                'gt_traj_mask': batch_dict['input_dict']['center_gt_trajs_mask'],
            }
        
        if self.flow_core.ctc_loss:
            loss_reg, loss_cls, batch_dict = self.flow_core.forward_ctc_loss(
                batch_dict, disp_dict, wb_dict,
                self.get_loss_input, self._update_denoiser_dict,
                consistency_targets=consistency_targets,   # used by the self-consistency pass
            )
        else:
            loss_reg, loss_cls, batch_dict = self.flow_core.forward_standard_loss(
                batch_dict, disp_dict, wb_dict,
                self.get_loss_input, self._update_denoiser_dict, consistency_targets
            )
        
        component_loss, component_loss_dict = self._compute_component_losses(batch_dict)
        loss_reg = loss_reg + component_loss
        
        if wb_dict is not None and component_loss_dict:
            wb_dict.update(component_loss_dict)
        
        if disp_dict is not None and component_loss_dict:
            for key, value in component_loss_dict.items():
                if key.startswith('displacement_'):
                    disp_dict[key] = value
        
        return loss_reg, loss_cls, batch_dict
    
    def _forward_sampling(self, batch_dict):
        if self.displacement_field is None:
            raise RuntimeError("Sampling requires USE_DISPLACEMENT_FIELD: True")

        if 'encoder_output' not in batch_dict:
            batch_dict = self.model.context_encoder(batch_dict)

        if hasattr(self, 'inference_steps'):
            num_steps = self.inference_steps
        else:
            # Fallback: derive the number of steps from the epoch
            epoch = max(
                getattr(self, 'current_epoch', 0) or 0,
                getattr(self.displacement_field, 'current_epoch', 0) or 0,
            )
            warmup_progress = min(1.0, epoch / max(1, self.displacement_field.warmup_epochs))
            num_steps = 4 if warmup_progress > 0.8 else 1

        displacement_trajs, displacement_scores = self.flow_core.displacement_sample(
            batch_dict, self.displacement_field, num_steps=num_steps
        )
        displacement_trajs = shift_data_to_denormalize(displacement_trajs, None, data_rescale=self.data_rescale)
        try:
            top_k = getattr(self.model_cfg.DMT, 'NUM_MOTION_MODES', 6)
        except Exception:
            top_k = 6

        if torch.isnan(displacement_scores).any() or (displacement_scores.sum(dim=1) == 0).any():
            B, K = displacement_scores.shape
            displacement_scores = torch.full((B, K), 1.0 / K, device=displacement_scores.device, dtype=displacement_scores.dtype)

        # Joint re-ranking: down-weight modes that collide with co-scene agents
        joint_rerank_cfg = getattr(self.model_cfg, 'DMT', None)
        if joint_rerank_cfg is not None:
            joint_cfg = getattr(joint_rerank_cfg, 'JOINT_ATTN', {}) or {}
            rerank_w = float(joint_cfg.get('RERANK_WEIGHT', 0.0))
            rerank_min = float(joint_cfg.get('RERANK_MIN_DIST', 1.5))
            if rerank_w > 0.0 and 'batch_sample_count' in batch_dict:
                displacement_scores = self._joint_collision_rerank(
                    displacement_trajs, displacement_scores,
                    batch_dict['batch_sample_count'],
                    min_dist=rerank_min, weight=rerank_w,
                )

        if getattr(self, 'output_selection', 'nms') == 'coverage':
            return self._predict_by_coverage(batch_dict, displacement_trajs, displacement_scores, top_k)

        # Allow ensemble to request more modes per model via batch_dict flag
        effective_top_k = batch_dict.get('ensemble_modes_per_model', top_k)
        effective_top_k = min(effective_top_k, displacement_scores.shape[1])

        # Optional score temperature at inference
        _ov_temp = getattr(self, '_override_score_temperature', None)
        if _ov_temp is not None:
            batch_dict['score_temperature'] = _ov_temp

        # Optional fixed NMS radius at inference
        _ov_nms = getattr(self, '_override_nms_radius', None)
        if _ov_nms is not None:
            _, _, _sel_idx = motion_utils.inference_distance_nms(
                displacement_scores, displacement_trajs,
                num_motion_modes=effective_top_k,
                lower_dist=float(_ov_nms), upper_dist=float(_ov_nms), scalar=0.0,
            )
            batch_dict['selected_idxs'] = _sel_idx

        if 'selected_idxs' in batch_dict:
            sel_idx = batch_dict['selected_idxs'][:, :effective_top_k].to(displacement_trajs.device)
            gather_idx = sel_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, displacement_trajs.shape[2], displacement_trajs.shape[3])
            displacement_trajs_top = torch.gather(displacement_trajs, dim=1, index=gather_idx)
            displacement_scores_top = torch.gather(displacement_scores, dim=1, index=sel_idx)
            displacement_scores_top = self._apply_score_fn(displacement_scores_top, batch_dict)
        else:
            topk_scores, topk_idxs = torch.topk(displacement_scores, k=effective_top_k, dim=1)
            gather_idx = topk_idxs.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, displacement_trajs.shape[2], displacement_trajs.shape[3])
            displacement_trajs_top = torch.gather(displacement_trajs, dim=1, index=gather_idx)
            displacement_scores_top = self._apply_score_fn(topk_scores, batch_dict)

        batch_dict['pred_scores'] = displacement_scores_top
        batch_dict['pred_trajs'] = displacement_trajs_top

        return displacement_trajs_top, displacement_scores_top, batch_dict

    def _predict_by_coverage(self, batch_dict, trajs, logits, top_k):
        """Pick the output with select_by_coverage. Also stores all candidates, which an ensemble pools."""
        pred = self.model.denoising_decoder.forward_ret_dict['pred_list'][-1][1]
        velocity = batch_dict['input_dict']['center_objects_world'][:, 7:9].to(trajs.device)
        candidates = {
            'trajs': trajs[..., :2],
            'log_probs': logits.log_softmax(dim=1),
            'gaussians': pred[:, :, list(STEPS), 2:5],
            'speed': velocity.norm(dim=-1),
        }
        idx, scores = select_by_coverage(**candidates, num_out=top_k, num_samples=self.coverage_samples)
        batch_dict['candidates'] = candidates
        batch_dict['final_scores'] = True     # scores are probabilities already, use them as they are
        batch_dict['pred_scores'] = scores
        batch_dict['pred_trajs'] = trajs[torch.arange(len(trajs), device=trajs.device)[:, None], idx]
        return batch_dict['pred_trajs'], scores, batch_dict

    def get_total_parameters(self):
        """Get total parameter count including all components."""
        main_params = sum(p.numel() for p in self.model.parameters())

        component_params = {}

        if self.displacement_field:
            displacement_params = self.displacement_field.get_parameter_count()
            if isinstance(displacement_params, dict):
                component_params['displacement_field'] = displacement_params.get('displacement_additional_params', 0)
            else:
                component_params['displacement_field'] = displacement_params
        else:
            component_params['displacement_field'] = 0
        total_params = main_params + sum(component_params.values())

        return {
            'main_model': main_params,
            **component_params,
            'total': total_params
        }
        
    def named_parameters(self, prefix: str = '', recurse: bool = True):
        """Get named parameters for all trainable components."""
        for name, param in self.model.named_parameters(prefix=f"{prefix}model." if prefix else "model.", recurse=recurse):
            yield name, param
        if self.displacement_field:
            for name, param in self.displacement_field.named_parameters():
                full_name = f"{prefix}displacement_field.{name}" if prefix else f"displacement_field.{name}"
                yield full_name, param
