# Copyright (c) 2025-present, Leandro Di Bella.
# Copyright (c) 2025-present, Qi Yan.
# Copyright (c) Shaoshuai Shi.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#####################################################################################
# Code is based on the Motion Transformer (https://arxiv.org/abs/2209.13508) implementation
# from https://github.com/sshaoshuai/MTR by Shaoshuai Shi, Li Jiang, Dengxin Dai, Bernt Schiele
####################################################################################


import pickle
import time
import re
import copy
import os
import numpy as np
import torch
import tqdm

from flows.utils.init_objective import prepare_denoiser_data
from flows.utils import common_utils, motion_utils
from flows.utils.coverage_selection import select_by_coverage
from .submission import serialize_single_batch, save_submission_file


def _ensemble_select_top6_endpoint_nms(pred_trajs, pred_scores, max_modes=6, nms_radius_override=None):
    """Endpoint NMS per agent.

    pred_trajs [N, K, T, 2], pred_scores [N, K] -> [N, max_modes, T, 2], [N, max_modes]
    """
    if not isinstance(pred_trajs, torch.Tensor):
        pred_trajs = torch.as_tensor(pred_trajs)
    if not isinstance(pred_scores, torch.Tensor):
        pred_scores = torch.as_tensor(pred_scores)

    N, K, T, D = pred_trajs.shape

    # batch_nms expects [N, K, T, 7] — pad 2D trajs to 7D
    if D < 7:
        pad = pred_trajs.new_zeros(N, K, T, 7 - D)
        trajs_7d = torch.cat([pred_trajs, pad], dim=-1)
    else:
        trajs_7d = pred_trajs

    if nms_radius_override is not None:
        sel_trajs_7d, sel_scores, _ = motion_utils.batch_nms(
            pred_trajs=trajs_7d, pred_scores=pred_scores,
            dist_thresh=float(nms_radius_override),
            num_ret_modes=max_modes,
        )
    else:
        sel_trajs_7d, sel_scores, _ = motion_utils.inference_distance_nms(
            pred_scores=pred_scores, pred_trajs=trajs_7d,
            num_motion_modes=max_modes,
        )

    # Back to original feature dim
    sel_trajs = sel_trajs_7d[..., :D]
    return sel_trajs, sel_scores


def _ensemble_weighted_trajectory_fusion(
    pred_trajs, pred_scores, max_modes=6, merge_radius=None
):
    """Weighted trajectory fusion: average candidates with nearby endpoints and add their scores.

    pred_trajs [N, K, T, D], pred_scores [N, K] -> [N, max_modes, T, D], [N, max_modes].
    merge_radius=None uses the adaptive MTR distance.
    """
    if not isinstance(pred_trajs, torch.Tensor):
        pred_trajs = torch.as_tensor(pred_trajs)
    if not isinstance(pred_scores, torch.Tensor):
        pred_scores = torch.as_tensor(pred_scores)

    N, K, T, D = pred_trajs.shape
    device = pred_trajs.device

    # Sort candidates by score (descending)
    sorted_idxs = pred_scores.argsort(dim=-1, descending=True)
    bs_expand = torch.arange(N, device=device)[:, None].expand(-1, K)
    sorted_trajs = pred_trajs[bs_expand, sorted_idxs]    # [N, K, T, D]
    sorted_scores = pred_scores[bs_expand, sorted_idxs]  # [N, K]

    # Compute per-agent adaptive merge radius if not fixed
    if merge_radius is not None:
        radii = torch.full((N,), float(merge_radius), device=device)
    else:
        # Adaptive: based on top-scoring trajectory arc-length (like MTR)
        top_trajs_xy = sorted_trajs[:, 0, :, :2]  # [N, T, 2]
        diffs = top_trajs_xy[:, 1:] - top_trajs_xy[:, :-1]  # [N, T-1, 2]
        arc_lengths = diffs.norm(dim=-1).sum(dim=-1)          # [N]
        radii = (2.5 + 1.5 * (arc_lengths - 10.0) / 40.0).clamp(2.5, 3.5)

    # Output buffers
    fused_trajs = pred_trajs.new_zeros(N, max_modes, T, D)    # weighted traj sum
    fused_weights = pred_scores.new_zeros(N, max_modes)        # weight sum (for avg)
    fused_scores = pred_scores.new_zeros(N, max_modes)         # consensus score
    fused_endpoints = pred_trajs.new_zeros(N, max_modes, 2)    # cluster center
    num_clusters = torch.zeros(N, dtype=torch.long, device=device)

    for k in range(K):
        cur_traj = sorted_trajs[:, k]       # [N, T, D]
        cur_score = sorted_scores[:, k]     # [N]
        cur_ep = cur_traj[:, -1, :2]        # [N, 2]

        alive = cur_score > 0               # skip zero-score padding

        # Distance from this candidate to each existing cluster endpoint
        dists = (cur_ep.unsqueeze(1) - fused_endpoints).norm(dim=-1)  # [N, M]
        # Mask empty clusters
        slot_mask = torch.arange(max_modes, device=device).unsqueeze(0) < num_clusters.unsqueeze(1)
        dists = dists.masked_fill(~slot_mask, float('inf'))

        min_dist, min_idx = dists.min(dim=-1)  # [N], [N]

        merge_mask = alive & (min_dist < radii)
        new_mask = alive & (~merge_mask) & (num_clusters < max_modes)

        # Merge into existing cluster
        if merge_mask.any():
            m_bs = torch.where(merge_mask)[0]
            m_ci = min_idx[merge_mask]
            w = cur_score[merge_mask]
            fused_trajs[m_bs, m_ci] += cur_traj[merge_mask] * w[:, None, None]
            fused_weights[m_bs, m_ci] += w
            fused_scores[m_bs, m_ci] += w
            # Recompute cluster endpoint as weighted average
            fused_endpoints[m_bs, m_ci] = (
                fused_trajs[m_bs, m_ci, -1, :2]
                / fused_weights[m_bs, m_ci, None].clamp(min=1e-8)
            )

        # Create new cluster
        if new_mask.any():
            n_bs = torch.where(new_mask)[0]
            n_slot = num_clusters[new_mask]
            w = cur_score[new_mask]
            fused_trajs[n_bs, n_slot] = cur_traj[new_mask] * w[:, None, None]
            fused_weights[n_bs, n_slot] = w
            fused_scores[n_bs, n_slot] = w
            fused_endpoints[n_bs, n_slot] = cur_ep[new_mask]
            num_clusters[new_mask] += 1

    # Normalize weighted trajectory sums → averaged trajectories
    w_expand = fused_weights.unsqueeze(-1).unsqueeze(-1).clamp(min=1e-8)
    fused_trajs = fused_trajs / w_expand

    # Sort output clusters by fused score (descending)
    sort_idx = fused_scores.argsort(dim=-1, descending=True)
    bs_idx = torch.arange(N, device=device)[:, None].expand(-1, max_modes)
    fused_trajs = fused_trajs[bs_idx, sort_idx]
    fused_scores = fused_scores[bs_idx, sort_idx]

    return fused_trajs, fused_scores


def deep_copy_dict(batch_dict, scores, trajs):
    batch_dict_copy = {}
    keys_to_del = ['denoiser_dict', 'encoder_output', 'denoiser_output', 'candidates']
    for key, val in batch_dict.items():
        if key not in keys_to_del:
            batch_dict_copy[key] = copy.deepcopy(val)
    batch_dict_copy['pred_scores'] = scores
    batch_dict_copy['pred_trajs'] = trajs
    return batch_dict_copy


def eval_one_epoch_ensemble(denoisers, test_loader, cfg, epoch_id, logger,
                            inter_pred=False, flag_submission=False, submission_info=None,
                            logger_iter_interval=50,
                            ensemble_max_modes=6, nms_radius=None, score_temperature=None,
                            modes_per_model=None, use_sigmoid_scores=False,
                            ensemble_score_norm='per_model',
                            ensemble_fusion='nms', coverage_samples=4096):
    """Evaluate an ensemble: pool the modes of all models, then keep 6.

    ensemble_score_norm:
        none: use the scores as they are
        per_model: every model gets the same total weight
        global: softmax over all candidates
    ensemble_fusion='coverage' pools all candidates of all models with equal weight and ignores the score options.
    """
    assert isinstance(denoisers, (list, tuple)) and len(denoisers) >= 2, 'Need >=2 denoisers for ensemble'

    dist_test = cfg.OPT.DIST_TRAIN
    eval_output_dir = cfg.SAVE_DIR.EVAL_OUTPUT_DIR
    test_set = test_loader.dataset

    pred_dicts = []
    scenario_predictions = []

    eval_steps_mode = getattr(cfg, 'EVAL_STEPS_MODE', 'baseline1')

    def _resolve_ensemble_primary_steps(model):
        try:
            requested_steps = int(getattr(model, 'inference_steps', 1))
        except Exception:
            requested_steps = 1
        return 1 if eval_steps_mode != 'requested' else max(1, requested_steps)

    if cfg.LOCAL_RANK == 0:
        if eval_steps_mode == 'requested':
            requested_list = [_resolve_ensemble_primary_steps(d) for d in denoisers]
            unique_steps = sorted(set(requested_list))
            if len(unique_steps) == 1:
                logger.info(f'ENSEMBLE REQUESTED-STEP EVALUATION ENABLED: {unique_steps[0]}-step inference')
            else:
                logger.info(f'ENSEMBLE REQUESTED-STEP EVALUATION ENABLED: per-member steps={requested_list}')
        else:
            logger.info('ENSEMBLE BASELINE1 EVALUATION ENABLED: forcing 1-step inference')
        logger.info(f'Ensemble score normalization: {ensemble_score_norm}')
        logger.info(f'Ensemble fusion strategy: {ensemble_fusion}')

    # Put all models in eval
    for d in denoisers:
        d.eval()

    if cfg.LOCAL_RANK == 0:
        progress_bar = tqdm.tqdm(total=len(test_loader), leave=True, desc='eval(ensemble)', dynamic_ncols=True)

    for i, batch_dict in enumerate(test_loader):
        disp_dict = {}

        with torch.no_grad():
            if 'center_gt_trajs' in batch_dict['input_dict']:
                batch_dict = prepare_denoiser_data(batch_dict, cfg.DATA_CONFIG.DATA_RESCALE, cfg.DEVICE)

            # Run each model and collect [N,K,T,2] + [N,K]
            trajs_list = []
            scores_list = []
            candidates = []
            base_batch_out = None

            for mi, denoiser in enumerate(denoisers):
                # Ensure a clean cache per model inference
                batch_dict['denoiser_dict'] = {}
                batch_dict.pop('encoder_output', None)
                batch_dict.pop('denoiser_output', None)
                # Signal to model how many modes to output (for ensemble pool)
                if modes_per_model is not None:
                    batch_dict['ensemble_modes_per_model'] = modes_per_model
                else:
                    batch_dict.pop('ensemble_modes_per_model', None)
                batch_dict['use_sigmoid_scores'] = use_sigmoid_scores

                # Respect the same evaluation-step policy as single-model evaluation.
                original_steps = getattr(denoiser, 'inference_steps', None)
                denoiser.inference_steps = _resolve_ensemble_primary_steps(denoiser)

                _, _, batch_out = denoiser(batch_dict, disp_dict=disp_dict if mi == 0 else {}, flag_sample=True)
                if base_batch_out is None:
                    base_batch_out = batch_out

                trajs_list.append(batch_out['pred_trajs'])
                scores_list.append(batch_out['pred_scores'])
                if ensemble_fusion == 'coverage':
                    candidates.append(batch_out.pop('candidates'))

                # Restore if it existed
                if original_steps is not None:
                    denoiser.inference_steps = original_steps

            # Give every model the same total score
            num_models = len(scores_list)
            if ensemble_score_norm == 'per_model':
                for si in range(num_models):
                    s = scores_list[si]                          # [N, K]
                    s_sum = s.sum(dim=1, keepdim=True).clamp(min=1e-8)
                    scores_list[si] = s / (s_sum * num_models)   # each model's K scores now sum to 1/Ne

            pred_trajs_all = torch.cat(trajs_list, dim=1)
            pred_scores_all = torch.cat(scores_list, dim=1)

            if ensemble_score_norm == 'global':
                pred_scores_all = torch.softmax(pred_scores_all, dim=1)

            # Score temperature: below 1 is sharper, above 1 is flatter
            _s_temp = score_temperature if score_temperature is not None else 1.0
            if _s_temp != 1.0:
                log_scores = torch.log(pred_scores_all.clamp(min=1e-8))
                pred_scores_all = torch.softmax(log_scores / _s_temp, dim=1)

            if ensemble_fusion == 'coverage':
                pool = {k: torch.cat([c[k] for c in candidates], dim=1) for k in ('trajs', 'log_probs', 'gaussians')}
                idx, pred_scores_ens = select_by_coverage(
                    **pool, speed=candidates[0]['speed'], num_out=ensemble_max_modes, num_samples=coverage_samples)
                pred_trajs_ens = pool['trajs'][torch.arange(len(idx), device=idx.device)[:, None], idx]
            elif ensemble_fusion == 'wtf':
                pred_trajs_ens, pred_scores_ens = _ensemble_weighted_trajectory_fusion(
                    pred_trajs_all, pred_scores_all, max_modes=ensemble_max_modes,
                    merge_radius=nms_radius,  # None = adaptive 2.5-3.5m
                )
            else:
                pred_trajs_ens, pred_scores_ens = _ensemble_select_top6_endpoint_nms(
                    pred_trajs_all, pred_scores_all, max_modes=ensemble_max_modes,
                    nms_radius_override=nms_radius,
                )

            # Use base output dict but replace predictions
            base_batch_out['pred_trajs'] = pred_trajs_ens
            base_batch_out['pred_scores'] = pred_scores_ens
            batch_cls_score = deep_copy_dict(base_batch_out, pred_scores_ens, pred_trajs_ens)

            final_pred_dicts = test_set.generate_prediction_dicts(
                batch_cls_score,
                inter_pred=inter_pred,
                flag_submission=flag_submission
            )
            pred_dicts += final_pred_dicts

            if flag_submission:
                scenario_predictions.extend(serialize_single_batch(final_pred_dicts, inter_pred))

        if cfg.LOCAL_RANK == 0 and (i % logger_iter_interval == 0 or i == 0 or i + 1 == len(test_loader)):
            progress_bar.update(i - progress_bar.n)
            progress_bar.refresh()

    if cfg.LOCAL_RANK == 0:
        progress_bar.close()

    if cfg.LOCAL_RANK != 0:
        return {}

    ret_dict = {}

    logger.info(f"Number of trajectories to evaluate (ensemble): {len(pred_dicts)}")
    result_pkl = os.path.join(eval_output_dir, 'result_denoiser_ensemble_endpoint_nms.pkl')
    with open(result_pkl, 'wb') as f:
        pickle.dump(pred_dicts, f)
    logger.info(f"Saved ensemble predictions to: {result_pkl}")

    if flag_submission:
        save_submission_file(scenario_predictions, inter_pred, eval_output_dir, cfg.OUTPUT_DIR_PREFIX, submission_info, logger)

    # Evaluate trajectory performance (same behavior as eval_one_epoch)
    def _get_latex_str(in_str):
        str_latex = in_str.split('\n')[-2].split(',')[:4]
        str_latex = [float(re.findall(r"[-+]?\d*\.\d+|\d+", s)[0]) for s in str_latex]
        str_latex = str_latex[1:] + [str_latex[0]]
        str_latex = ' & '.join(['{:.4f}'.format(float(s)) for s in str_latex])
        return str_latex

    if test_set.mode in ['eval', 'inter_eval']:
        logger.info(f'Starting evaluation for ensemble with {len(pred_dicts)} predictions...')
        result_str, result_dict = test_set.evaluation(pred_dicts, inter_pred=inter_pred)
        logger.info('\n{:s} {:s} output results {:s}'.format('*' * 20, 'ensemble', '*' * 20) + '\n'.join(result_str.split('\n')[-7:]))
        result_latex = _get_latex_str(result_str)
        logger.info('ensemble output results in latex-friendly format: ' + result_latex)
        result_dict = {'ensemble_' + key: val for key, val in result_dict.items()}
        ret_dict.update(result_dict)
    else:
        logger.info(f"Skip ensemble evaluation: test_set.mode={test_set.mode!r}")

    return ret_dict


def eval_one_epoch(denoiser, test_loader, cfg, epoch_id, logger,  
                   inter_pred=False, flag_submission=False, submission_info=None,
                   logger_iter_interval=50):
    """
    Evaluate model for one epoch.
    """
    # Init
    dist_test = cfg.OPT.DIST_TRAIN
    eval_output_dir = cfg.SAVE_DIR.EVAL_OUTPUT_DIR

    test_set = test_loader.dataset

    pred_dicts = []
    scenario_predictions = []                       # submission format

    # baseline1 always evaluates one step, requested uses denoiser.inference_steps
    eval_steps_mode = getattr(cfg, 'EVAL_STEPS_MODE', 'baseline1')
    try:
        requested_steps = int(getattr(denoiser, 'inference_steps', 1))
    except Exception:
        requested_steps = 1
    primary_steps = 1 if eval_steps_mode != 'requested' else max(1, requested_steps)
    primary_keyword = '1-step' if primary_steps == 1 else f'{primary_steps}-step'
    
    # Log evaluation mode
    if eval_steps_mode == 'requested':
        logger.info(f'REQUESTED-STEP EVALUATION ENABLED: {primary_keyword} inference')

    # Adjust the model for evaluation
    logger.info('*************** EPOCH %s EVALUATION *****************' % epoch_id)
    
    # Log the settings
    if cfg.LOCAL_RANK == 0:
        logger.info("="*80)
        logger.info("EVALUATION SETTINGS")
        logger.info("="*80)
        
        # Get denoiser config
        check_denoiser = denoiser.module if hasattr(denoiser, 'module') else denoiser
        
        # Log FM settings
        if hasattr(check_denoiser, 'objective'):
            logger.info(f"  Objective: {check_denoiser.objective}")
        if hasattr(check_denoiser, 'flow_core'):
            logger.info(f"  T_schedule: {check_denoiser.flow_core.t_schedule}")
            logger.info(f"  Sampling timesteps: {check_denoiser.flow_core.sampling_timesteps}")
        
        # Log displacement settings
        if hasattr(check_denoiser, 'displacement_field') and check_denoiser.displacement_field:
            ts = check_denoiser.displacement_field
            sampling_cfg = ts.fm_cfg.get('DISPLACEMENT_SAMPLING', {}) if ts.fm_cfg else {}
            logger.info(f"  Displacement field enabled: True")
            logger.info(f"  Num steps: {sampling_cfg.get('NUM_STEPS', 1)}")
            logger.info(f"  Time schedule: {sampling_cfg.get('TIME_SCHEDULE', 'linear')}")
            logger.info(f"  Noise strategy: {sampling_cfg.get('NOISE_STRATEGY', 'gaussian')}")
            
            # Log prior settings
            if hasattr(ts, 'prior_network') and ts.prior_network is not None:
                use_prior = (hasattr(ts, 'current_epoch') and hasattr(ts, 'prior_warmup_epochs') and 
                            ts.current_epoch >= ts.prior_warmup_epochs)
                logger.info(f"  Prior network: Enabled (active={use_prior})")
                logger.info(f"  Prior tau: {ts.prior_tau}")
                logger.info(f"  Prior sigma_min: {ts.prior_sigma_min}")
                logger.info(f"  Prior warmup_epochs: {ts.prior_warmup_epochs}")
                logger.info(f"  Prior detach: {ts.prior_detach_from_cfm}")
            else:
                logger.info(f"  Prior network: Disabled")
        
        logger.info("="*80)
    
    if dist_test:
        if not isinstance(denoiser, torch.nn.parallel.DistributedDataParallel):
            # DDP needs trainable parameters; EMA models have none
            has_trainable_params = any(p.requires_grad for p in denoiser.parameters())
            
            if has_trainable_params:
                num_gpus = torch.cuda.device_count()
                local_rank = cfg.LOCAL_RANK % num_gpus
                denoiser = torch.nn.parallel.DistributedDataParallel(
                        denoiser,
                        device_ids=[local_rank],
                        broadcast_buffers=False
                )
            else:
                # Skip DDP wrapping - model has no trainable parameters (EMA model during eval)
                if cfg.LOCAL_RANK == 0:
                    logger.info("Skipping DDP wrapper: No trainable parameters (EMA model in eval mode)")
    denoiser.eval()

    if cfg.LOCAL_RANK == 0:
        progress_bar = tqdm.tqdm(total=len(test_loader), leave=True, desc='eval', dynamic_ncols=True)

    # Evaluation loop
    start_time = time.time()
    
    # Initialize timing statistics
    timing_stats = {
        'total_time': [],                # full batch wall time
        'denoiser_time': [],             # legacy per-batch inference time (wall)
        'inference_wall_time': [],       # model call wall (synced around denoiser())
        'inference_gpu_time': [],        # gpu-synchronized model call time
        'num_samples': 0,
        'forward_calls': [],             # backbone forward() calls per batch (if profiling)
    }
    enable_timing = getattr(cfg, 'ENABLE_TIMING', True)
    # Track peak GPU memory
    if enable_timing and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    profiling_flag = bool(getattr(cfg, 'PROFILE_INFERENCE', True) or os.environ.get('FLOWS_PROFILE_INFERENCE'))
    if profiling_flag and hasattr(denoiser, 'enable_inference_profiling'):
        try:
            denoiser.enable_inference_profiling()
        except Exception:
            pass

    for i, batch_dict in enumerate(test_loader):
        disp_dict = {}
        batch_start_time = time.time() if enable_timing else None
        
        with torch.no_grad():
            """prepare data for denoiser model"""
            prep_start = time.time() if enable_timing else None
            if 'center_gt_trajs' in batch_dict['input_dict']:
                batch_dict = prepare_denoiser_data(batch_dict, cfg.DATA_CONFIG.DATA_RESCALE, cfg.DEVICE)
            
            batch_dict['denoiser_dict'] = {}

            """create more samples in a for loop"""
            # Reset forward call counter prior to inference if profiling
            if profiling_flag and hasattr(denoiser, 'reset_forward_call_counter'):
                try:
                    denoiser.reset_forward_call_counter()
                except Exception:
                    pass

            if enable_timing:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                inference_start_gpu = time.time()
                inference_start_wall = inference_start_gpu
            
            # Run inference
            if hasattr(denoiser, 'inference_steps'):
                original_steps = denoiser.inference_steps
            else:
                original_steps = None

            denoiser.inference_steps = primary_steps
            
            pred_trajs, pred_cls_logits, batch_dicts = denoiser(batch_dict, disp_dict=disp_dict, flag_sample=True)
            
            if enable_timing:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    inference_end_gpu = time.time()
                else:
                    inference_end_gpu = time.time()
                inference_end_wall = inference_end_gpu
            
            """use denoiser cls score for NMS"""
            pred_scores_cls_nms = batch_dicts['pred_scores']
            pred_trajs_cls_nms = batch_dicts['pred_trajs']

            batch_cls_score = deep_copy_dict(batch_dicts, pred_scores_cls_nms, pred_trajs_cls_nms)

            final_pred_dicts = test_set.generate_prediction_dicts(batch_cls_score, 
                                                                  inter_pred=inter_pred, 
                                                                  flag_submission=flag_submission)
            pred_dicts += final_pred_dicts  # primary predictions

            if flag_submission:
                scenario_predictions.extend(serialize_single_batch(final_pred_dicts, inter_pred))

            # Restore original inference steps
            if original_steps is not None:
                denoiser.inference_steps = original_steps
            elif hasattr(denoiser, 'inference_steps'):
                delattr(denoiser, 'inference_steps')

            B, K, T = pred_trajs.size()[:3]
            
            # Collect timing statistics
            if enable_timing:
                batch_end_time = time.time()
                batch_total_time = batch_end_time - batch_start_time
                timing_stats['total_time'].append(batch_total_time)
                timing_stats['inference_wall_time'].append(inference_end_wall - inference_start_wall)
                timing_stats['inference_gpu_time'].append(inference_end_gpu - inference_start_gpu)
                timing_stats['denoiser_time'].append(inference_end_gpu - inference_start_gpu)
                timing_stats['num_samples'] += B
                if profiling_flag and hasattr(denoiser, 'get_forward_call_counter'):
                    try:
                        timing_stats['forward_calls'].append(denoiser.get_forward_call_counter())
                    except Exception:
                        pass

        ### end of torch.no_grad() ###
    
        # log the evaluation results
        if cfg.LOCAL_RANK == 0 and (i % logger_iter_interval == 0 or i == 0 or i + 1== len(test_loader)):
            past_time = progress_bar.format_dict['elapsed']
            second_each_iter = past_time / max(i, 1.0)
            remaining_time = second_each_iter * (len(test_loader) - i)
            disp_str = ', '.join([f'{key}={val:.3f}' for key, val in disp_dict.items() if key != 'lr'])
            batch_size = batch_dict.get('batch_size', None)
            logger.info(f'eval: epoch={epoch_id}, batch_iter={i}/{len(test_loader)}, batch_size={batch_size}, iter_cost={second_each_iter:.2f}s, '
                        f'time_cost: {progress_bar.format_interval(past_time)}/{progress_bar.format_interval(remaining_time)}, '
                        f'{disp_str}')
    ### end of evaluation loop ###

    """eval data saving and logging"""
    if cfg.LOCAL_RANK == 0:
        progress_bar.close()

    if dist_test:
        # Add explicit barrier before merging to ensure all GPUs finished inference
        logger.info('Synchronizing GPUs before merging results...')
        torch.distributed.barrier()
        
        # Check for size mismatches across GPUs before merge
        local_count = torch.tensor([len(pred_dicts)], device=torch.cuda.current_device())
        all_counts = [torch.zeros_like(local_count) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(all_counts, local_count)
        all_counts_cpu = [c.item() for c in all_counts]
        
        if cfg.LOCAL_RANK == 0:
            logger.info(f'Prediction counts per GPU: {all_counts_cpu}')
            if len(set(all_counts_cpu)) > 1:
                logger.warning(f'MISMATCH DETECTED: GPUs have different result counts!')
        
        logger.info(f'Total number of samples before merging from multiple GPUs: {len(pred_dicts)}')
        logger.info('Starting distributed merge...')
        pred_dicts = common_utils.merge_results_dist(pred_dicts, len(test_set), tmpdir=os.path.join(eval_output_dir, 'tmpdir'))
        logger.info('Completed distributed merge')
        if cfg.LOCAL_RANK == 0:
            logger.info(f'Total number of samples after merging from multiple GPUs (removing duplicate): {len(pred_dicts)}')
        
        if flag_submission:
            torch.distributed.barrier()
            scenario_predictions = common_utils.merge_results_dist(scenario_predictions, len(test_set), tmpdir=os.path.join(eval_output_dir, 'tmpdir'))

    logger.info('*************** Performance of EPOCH %s *****************' % epoch_id)
    sec_per_example = (time.time() - start_time) / len(test_loader.dataset)
    
    # INFERENCE TIMING SUMMARY
    if enable_timing and len(timing_stats['total_time']) > 0:
        logger.info('='*80)
        logger.info('INFERENCE TIMING STATISTICS')
        logger.info('='*80)
        
        total_times = np.array(timing_stats['total_time'])
        denoiser_times = np.array(timing_stats['denoiser_time'])
        num_samples = timing_stats['num_samples']
        
        # Overall statistics
        logger.info(f"Overall Performance:")
        logger.info(f"   Total samples evaluated: {num_samples}")
        logger.info(f"   Total wall time: {(time.time() - start_time):.2f}s")
        logger.info(f"   Average time per batch: {total_times.mean():.4f}s ± {total_times.std():.4f}s")
        logger.info(f"   Average time per sample: {(total_times.sum() / num_samples):.4f}s")
        logger.info(f"   Throughput: {num_samples / total_times.sum():.2f} samples/sec")
        # Peak GPU memory over the eval loop (per-process).
        if torch.cuda.is_available():
            logger.info(f"   Peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 1024**3:.3f} GB "
                        f"(reserved: {torch.cuda.max_memory_reserved() / 1024**3:.3f} GB)")
        # Additional inference-only metrics
        if timing_stats['inference_wall_time']:
            inf_wall = np.array(timing_stats['inference_wall_time'])
            logger.info(f"   Avg pure model call wall: {inf_wall.mean():.4f}s ± {inf_wall.std():.4f}s")
        if timing_stats['inference_gpu_time']:
            inf_gpu = np.array(timing_stats['inference_gpu_time'])
            logger.info(f"   Avg pure model call GPU-synced: {inf_gpu.mean():.4f}s ± {inf_gpu.std():.4f}s")
        if timing_stats['forward_calls']:
            fwd = np.array(timing_stats['forward_calls'])
            logger.info(f"   Mean backbone forward() calls / batch: {fwd.mean():.2f} (total {fwd.sum():.0f})")
            logger.info(f"   Approx forward() calls / sample: {(fwd.sum()/num_samples):.4f}")
        
        # Component timing breakdown
        logger.info(f"\nComponent Timing Breakdown (per batch):")
        logger.info(f"   Denoiser forward: {denoiser_times.mean():.4f}s ± {denoiser_times.std():.4f}s ({100*denoiser_times.mean()/total_times.mean():.1f}%)")
        logger.info(f"   Post-processing: {(total_times - denoiser_times).mean():.4f}s ± {(total_times - denoiser_times).std():.4f}s ({100*(1 - denoiser_times.mean()/total_times.mean()):.1f}%)")
        
        # Percentile statistics
        logger.info(f"\nLatency Percentiles (per sample):")
        per_sample_times = total_times / (len(test_loader.dataset) / len(total_times))
        logger.info(f"   p50 (median): {np.percentile(per_sample_times, 50):.4f}s")
        logger.info(f"   p90: {np.percentile(per_sample_times, 90):.4f}s")
        logger.info(f"   p95: {np.percentile(per_sample_times, 95):.4f}s")
        logger.info(f"   p99: {np.percentile(per_sample_times, 99):.4f}s")
        
        logger.info('='*80)
        
        # Store timing stats in cfg for potential later use
        cfg.TIMING_RESULTS = {
            'mean_time_per_sample': total_times.sum() / num_samples,
            'throughput': num_samples / total_times.sum(),
            'denoiser_time_fraction': denoiser_times.mean() / total_times.mean(),
            'p95_latency': np.percentile(per_sample_times, 95),
            'inference_wall_mean': float(np.array(timing_stats['inference_wall_time']).mean()) if timing_stats['inference_wall_time'] else None,
            'inference_gpu_mean': float(np.array(timing_stats['inference_gpu_time']).mean()) if timing_stats['inference_gpu_time'] else None,
            'forward_calls_total': int(np.array(timing_stats['forward_calls']).sum()) if timing_stats['forward_calls'] else 0,
        }
    logger.info('Generate label finished(sec_per_example: %.4f second).' % sec_per_example)

    if cfg.LOCAL_RANK != 0:
        return {}

    ret_dict = {}

    logger.info(f"Number of trajectories to evaluate ({primary_keyword}): {len(pred_dicts):d}")
    
    with open(os.path.join(eval_output_dir, f'result_denoiser_{primary_steps}step.pkl'), 'wb') as f:
        pickle.dump(pred_dicts, f)
    
    if flag_submission:
        save_submission_file(scenario_predictions, inter_pred, eval_output_dir, cfg.OUTPUT_DIR_PREFIX, submission_info, logger)

    """evaluate trajectory performance"""
    def _get_latex_str(in_str):
        # Format the result line for latex
        str_latex = in_str.split('\n')[-2].split(',')[:4]
        str_latex = [float(re.findall(r"[-+]?\d*\.\d+|\d+", s)[0]) for s in str_latex]
        str_latex = str_latex[1:] + [str_latex[0]]
        str_latex = ' & '.join(['{:.4f}'.format(float(s)) for s in str_latex])
        return str_latex
    
    def _eval_and_log(pred_dicts, keyword):
        if len(pred_dicts):
            logger.info(f'Starting evaluation for {keyword} with {len(pred_dicts)} predictions...')
            # Only rank 0 gets here, so no barrier
            
            result_str, result_dict = test_set.evaluation(pred_dicts, inter_pred=inter_pred)
            logger.info('\n{:s} {:s} output results {:s}'.format('*' * 20, keyword, '*' * 20) + '\n'.join(result_str.split('\n')[-7:]))
            result_latex = _get_latex_str(result_str)
            logger.info('{:s} output results in latex-friendly format: '.format(keyword) + result_latex)
            result_dict = {'{:s}_'.format(keyword) + key: val for key, val in result_dict.items()}
            ret_dict.update(result_dict)
            
            logger.info(f'Completed evaluation for {keyword}')
        else:
            logger.info("Skip {:s} results evaluation as no relevant results are available.".format(keyword))
    
    if test_set.mode in ['eval', 'inter_eval']:
        # Evaluate primary predictions
        _eval_and_log(pred_dicts, primary_keyword)
        
    logger.info('Result is save to %s' % eval_output_dir)
    logger.info('****************Evaluation done.*****************')

    return ret_dict

