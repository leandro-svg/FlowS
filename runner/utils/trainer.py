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


import numpy as np
import glob
import os
import matplotlib.pyplot as plt
import torch
import tqdm
from torch.nn.utils import clip_grad_norm_
from flows.utils.init_objective import prepare_denoiser_data
from utils.tester import eval_one_epoch
import wandb


def _get_next_batch(dataloader_iter, train_loader, logger, cur_it):
    """Get next batch, reset iterator if needed."""
    try:
        return next(dataloader_iter)
    except StopIteration:
        dataloader_iter = iter(train_loader)
        logger.info(f'Resetting dataloader iterator at iter {cur_it}')
        return next(dataloader_iter)


def _log_training_info(logger, cur_epoch, total_epochs, accumulated_iter, cur_it, 
                      total_it_each_epoch, batch_size, second_each_iter, 
                      trained_time_each_epoch, remaining_second_each_epoch,
                      trained_time_past_all, remaining_second_all, disp_dict, tbar):
    """Log training information to console."""
    disp_str = ', '.join([f'{key}={val:.3f}' for key, val in disp_dict.items() if key != 'lr'])
    disp_str += f', lr={disp_dict["lr"]:.3e}'
    
    logger.info(
        f'epoch: {cur_epoch}/{total_epochs}, acc_iter={accumulated_iter}, '
        f'cur_iter={cur_it}/{total_it_each_epoch}, batch_size={batch_size}, '
        f'iter_cost={second_each_iter:.2f}s, '
        f'time_cost(epoch): {tbar.format_interval(trained_time_each_epoch)}/'
        f'{tbar.format_interval(remaining_second_each_epoch)}, '
        f'time_cost(all): {tbar.format_interval(trained_time_past_all)}/'
        f'{tbar.format_interval(remaining_second_all)}, {disp_str}')


def _log_to_wandb(wb_log, cur_lr, wb_dict, grad_total_norm, accumulated_iter):
    """Log metrics to wandb."""
    if wb_log is None:
        return
        
    # Log all metrics in a single call to ensure step consistency
    log_dict = {
        'meta_data/learning_rate': cur_lr,
        'train/grad_total_norm': grad_total_norm,
        'iteration': accumulated_iter  # Add iteration step
    }
    
    for key, val in wb_dict.items():
        if 'denoiser_loss_per_level' in key:
            # Create matplotlib figure for loss per level
            fig = plt.figure()
            t_plot = np.array(list(val.keys()))
            val_plot = np.array(list(val.values()))
            flag_valid = val_plot > 0
            plt.plot(t_plot[flag_valid], val_plot[flag_valid], '-o')
            plt.xlim(t_plot.min(), t_plot.max())
            plt.xlabel('Noise level')
            plt.ylabel('Loss')
            log_dict[f'train/{key}'] = wandb.Image(fig)
            plt.close(fig)
        else:
            log_dict[f'train/{key}'] = val
    
    # Log all metrics at once with the same step
    wb_log.log(log_dict)


def _should_save_checkpoint(trained_epoch, ckpt_save_interval, total_epochs, rank):
    """Check if checkpoint should be saved."""
    return (trained_epoch % ckpt_save_interval == 0 or 
            trained_epoch in [1, 30, 40] or 
            trained_epoch > total_epochs - 5) and rank == 0


def _should_run_eval(test_loader, trained_epoch, ckpt_save_interval, total_epochs):
    """Check if evaluation should be run."""
    return (test_loader is not None and 
            (trained_epoch % ckpt_save_interval == 0 or 
             trained_epoch in [1, 30, 40] or 
             trained_epoch > total_epochs - 10))


def _cleanup_old_checkpoints(ckpt_save_dir, max_ckpt_save_num):
    """Remove old checkpoints to maintain limit."""
    ckpt_list = glob.glob(os.path.join(ckpt_save_dir, 'checkpoint_epoch_*.pth'))
    ckpt_list.sort(key=os.path.getmtime)
    
    if len(ckpt_list) >= max_ckpt_save_num:
        for cur_file_idx in range(len(ckpt_list) - max_ckpt_save_num + 1):
            os.remove(ckpt_list[cur_file_idx])


def _get_map_score(wb_dict):
    """Extract mAP score from wandb dict."""
    if 'denoiser_mAP' in wb_dict:
        return wb_dict['denoiser_mAP']
    elif '1-step_mAP' in wb_dict:
        return wb_dict['1-step_mAP']
    elif 'mAP' in wb_dict:
        return wb_dict['mAP']
    else:
        raise ValueError(f'No mAP in wb_dict. Available keys: {list(wb_dict.keys())}')


def _update_best_model_record(best_record_file, trained_epoch, map_score):
    """Update best model record file."""
    try:
        with open(best_record_file, 'r') as f:
            best_src_data = f.readlines()
        best_performance = float(best_src_data[-1].strip().split(' ')[-1])
    except:
        with open(best_record_file, 'a') as f:
            pass
        best_performance = -1
        best_src_data = []

    with open(best_record_file, 'a') as f:
        print(f'epoch_{trained_epoch} mAP {map_score}', file=f)

    return best_performance, best_src_data


def train_one_epoch(denoiser, optimizer, scheduler, train_loader, ema_helper, cfg,
                    cur_epoch, accumulated_iter, logger, wb_log, tbar, 
                    leave_pbar=False, ckpt_save_time_interval=300, logger_iter_interval=50):
    """Train for one epoch."""
    rank = cfg.LOCAL_RANK
    total_epochs = cfg.OPT.NUM_EPOCHS
    ckpt_save_dir = cfg.SAVE_DIR.CKPT_DIR

    ckpt_save_cnt = 1
    total_it_each_epoch = len(train_loader)
    dataloader_iter = iter(train_loader)
    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar, desc='train', dynamic_ncols=True)
    start_it = accumulated_iter % total_it_each_epoch

    denoiser.train()
    
    # Set the epoch on the unwrapped module
    check_denoiser = denoiser.module if hasattr(denoiser, 'module') else denoiser
    if hasattr(check_denoiser, 'set_epoch'):
        check_denoiser.set_epoch(cur_epoch)
        # Log epoch update for debugging
        if hasattr(check_denoiser, 'displacement_field') and check_denoiser.displacement_field and logger:
            logger.info(f"DisplacementField epoch update: epoch={cur_epoch}, displacement_enabled={getattr(check_denoiser.displacement_field, 'displacement_enabled', 'N/A')}")
        elif hasattr(check_denoiser, 'use_displacement_field') and check_denoiser.use_displacement_field and logger:
            logger.info(f"Displacement field enabled but displacement_field component not found")
    
    for cur_it in range(start_it, total_it_each_epoch):
        # Get batch data
        batch_dict = _get_next_batch(dataloader_iter, train_loader, logger, cur_it)
        cur_lr = optimizer.param_groups[0]['lr']

        # Forward pass
        optimizer.zero_grad()
        batch_dict['cur_epoch'] = cur_epoch
        batch_dict = prepare_denoiser_data(batch_dict, cfg.DATA_CONFIG.DATA_RESCALE, cfg.DEVICE)

        disp_dict, wb_dict = {}, {}
        loss_denoiser_reg, loss_denoiser_cls, batch_dict = denoiser(batch_dict, disp_dict=disp_dict, wb_dict=wb_dict)
        loss = loss_denoiser_reg + loss_denoiser_cls

        # Skip batches with a non-finite loss
        loss_components = {
            'reg': loss_denoiser_reg,
            'cls': loss_denoiser_cls,
        }
        
        if not torch.isfinite(loss):
            # Log detailed diagnostics
            if logger:
                t_info = "N/A"
                dt_info = "N/A"
                if 'denoiser_dict' in batch_dict:
                    if 'denoiser_t' in batch_dict['denoiser_dict']:
                        t = batch_dict['denoiser_dict']['denoiser_t']
                        t_info = f"[{t.min():.6f}, {t.max():.6f}], mean={t.mean():.6f}"
                    if 'denoiser_dt' in batch_dict['denoiser_dict']:
                        dt = batch_dict['denoiser_dict']['denoiser_dt']
                        dt_info = f"[{dt.min():.6f}, {dt.max():.6f}], mean={dt.mean():.6f}"
                
                # Check which component is non-finite
                bad_components = []
                for name, val in loss_components.items():
                    if not torch.isfinite(val):
                        bad_components.append(f"{name}={val.item():.3f}")
                
                logger.error(
                    f"SKIP BATCH: Non-finite loss detected! "
                    f"epoch={cur_epoch}, iter={cur_it}/{total_it_each_epoch}, "
                    f"loss_total={loss.item():.3f}, "
                    f"bad_components=[{', '.join(bad_components)}], "
                    f"t={t_info}, dt={dt_info}"
                )
            
            # Reset gradients and skip to next iteration
            optimizer.zero_grad(set_to_none=True)
            continue

        # Backward pass
        loss.backward()
        
        grad_total_norm = clip_grad_norm_(denoiser.parameters(), cfg.OPT.GRAD_NORM_CLIP)
        optimizer.step()

        # Update EMA and scheduler
        if ema_helper is not None:
            [ema.update() for ema in ema_helper]
        scheduler.step()

        accumulated_iter += 1
        disp_dict.update({'loss_total': loss.item(), 'lr': cur_lr})
        wb_dict.update({'loss_total': loss.item()})
        
        # Track consistency/FM ratio from batch_dict
        if 'consistency_size' in batch_dict and 'flow_size' in batch_dict:
            consistency_size = batch_dict['consistency_size']
            flow_size = batch_dict['flow_size']
            total_samples = consistency_size + flow_size
            if total_samples > 0:
                wb_dict['displacement/consistency_ratio'] = consistency_size / total_samples
                wb_dict['displacement/flow_ratio'] = flow_size / total_samples
                wb_dict['displacement/consistency_count'] = float(consistency_size)
                wb_dict['displacement/flow_count'] = float(flow_size)
        
        # Logging
        if rank == 0:
            if (accumulated_iter % logger_iter_interval == 0 or 
                cur_it == start_it or cur_it + 1 == total_it_each_epoch):
                
                # Calculate timing info
                trained_time_past_all = tbar.format_dict['elapsed']
                second_each_iter = pbar.format_dict['elapsed'] / max(cur_it - start_it + 1, 1.0)
                trained_time_each_epoch = pbar.format_dict['elapsed']
                remaining_second_each_epoch = second_each_iter * (total_it_each_epoch - cur_it)
                remaining_second_all = second_each_iter * ((total_epochs - cur_epoch) * total_it_each_epoch - cur_it)

                batch_size = batch_dict.get('batch_size', None)
                _log_training_info(logger, cur_epoch, total_epochs, accumulated_iter, cur_it,
                                 total_it_each_epoch, batch_size, second_each_iter,
                                 trained_time_each_epoch, remaining_second_each_epoch,
                                 trained_time_past_all, remaining_second_all, disp_dict, tbar)
            if wb_log is not None:
                _log_to_wandb(wb_log, cur_lr, wb_dict, grad_total_norm, accumulated_iter)
            
            # Log prior network statistics every 50 iterations
            if (cur_it % 500 == 0 and 
                hasattr(check_denoiser, 'displacement_field') and check_denoiser.displacement_field and 
                hasattr(check_denoiser.displacement_field, 'prior_network') and 
                check_denoiser.displacement_field.prior_network is not None and
                wb_log is not None):
                try:
                    with torch.no_grad():
                        prior_net = check_denoiser.displacement_field.prior_network
                        # Use a small batch sample to compute stats
                        if 'encoder_output' in batch_dict and 'center_objects_feature' in batch_dict['encoder_output']:
                            context_sample = batch_dict['encoder_output']['center_objects_feature'][:min(8, batch_dict['encoder_output']['center_objects_feature'].shape[0])]
                            mu, log_sigma, pi = prior_net(context_sample)
                            sigma = torch.exp(log_sigma)
                            
                            prior_stats = {
                                'prior/mu_mean_norm': mu.norm(dim=-1).mean().item(),
                                'prior/mu_std_norm': mu.norm(dim=-1).std().item(),
                                'prior/sigma_mean': sigma.mean().item(),
                                'prior/sigma_std': sigma.std().item(),
                                'prior/frozen': int(check_denoiser.displacement_field.prior_frozen),
                                'iteration': accumulated_iter,
                            }
                            
                            if pi is not None:
                                prior_stats['prior/pi_entropy'] = -(pi * torch.log(pi + 1e-8)).sum(dim=-1).mean().item()
                                prior_stats['prior/pi_max'] = pi.max(dim=-1)[0].mean().item()
                            
                            # Endpoint diversity
                            endpoints = mu[:, :, -1, :]  # [B, K, 2]
                            if endpoints.shape[0] > 1:
                                dists = torch.cdist(endpoints, endpoints)  # [B, K, K]
                                triu_mask = torch.triu(torch.ones_like(dists[0]), diagonal=1).bool()
                                valid_dists = dists[:, triu_mask].flatten()
                                if valid_dists.numel() > 0:
                                    prior_stats['prior/endpoint_diversity'] = valid_dists.mean().item()
                            
                            wb_log.log(prior_stats)
                except Exception as e:
                    if rank == 0:
                        logger.warning(f"Failed to log prior stats: {e}")

            # Save checkpoint during training
            time_past_this_epoch = pbar.format_dict['elapsed']
            if time_past_this_epoch // ckpt_save_time_interval >= ckpt_save_cnt:
                ckpt_name = os.path.join(ckpt_save_dir, 'latest_model')
                save_checkpoint(checkpoint_state(denoiser, optimizer, ema_helper, cur_epoch, accumulated_iter), filename=ckpt_name)
                logger.info(f'Save latest model at epoch {cur_epoch} and iter {accumulated_iter} to {ckpt_name}')
                ckpt_save_cnt += 1

    if rank == 0:
        pbar.close()

    return accumulated_iter


def train_model(denoiser, optimizer, scheduler, train_loader, ema_helper, cfg, 
                start_epoch, start_iter, logger, wb_log, train_sampler=None, test_loader=None, 
                ckpt_save_interval=1, ckpt_save_time_interval=300, max_ckpt_save_num=50, 
                logger_iter_interval=50):
    """Main training loop."""
    accumulated_iter = start_iter
    total_epochs = cfg.OPT.NUM_EPOCHS
    rank = cfg.LOCAL_RANK
    ckpt_save_dir = cfg.SAVE_DIR.CKPT_DIR
    eval_output_dir = cfg.SAVE_DIR.EVAL_OUTPUT_DIR

    # Define wandb metrics to use different step scales
    if rank == 0 and wb_log is not None:
        # Training metrics use iteration steps
        wandb.define_metric("train/*", step_metric="iteration")
        # Evaluation metrics use epoch steps
        wandb.define_metric("eval/*", step_metric="epoch")
        # Meta data can use either
        wandb.define_metric("meta_data/*", step_metric="iteration")

    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        for cur_epoch in tbar:
            torch.cuda.empty_cache()

            # Set epoch for distributed training
            if train_sampler is not None:
                train_sampler.set_epoch(cur_epoch)

            trained_epoch = cur_epoch + 1
            flag_save_ckpt = _should_save_checkpoint(trained_epoch, ckpt_save_interval, total_epochs, rank)
            flag_run_eval = _should_run_eval(test_loader, trained_epoch, ckpt_save_interval, total_epochs)

            # Train one epoch
            accumulated_iter = train_one_epoch(
                denoiser, optimizer, scheduler, train_loader, ema_helper, cfg,
                cur_epoch, accumulated_iter, logger, wb_log, tbar, 
                leave_pbar=(cur_epoch + 1 == total_epochs),
                ckpt_save_time_interval=ckpt_save_time_interval, 
                logger_iter_interval=logger_iter_interval)

            # Save checkpoint
            if flag_save_ckpt:
                _cleanup_old_checkpoints(ckpt_save_dir, max_ckpt_save_num)
                ckpt_name = os.path.join(ckpt_save_dir, f'checkpoint_epoch_{trained_epoch:03d}_iter_{accumulated_iter:06d}')
                save_checkpoint(checkpoint_state(denoiser, optimizer, ema_helper, cur_epoch, accumulated_iter), filename=ckpt_name)

            # Evaluation
            if flag_run_eval:
                torch.cuda.empty_cache()

                # Evaluate with the EMA model if available
                eval_denoiser = denoiser
                if ema_helper is not None and len(ema_helper) > 0:
                    logger.info("Using EMA model for evaluation")
                    # Swap in the EMA model
                    denoiser_unwrapped = eval_denoiser.module if hasattr(eval_denoiser, 'module') else eval_denoiser
                    original_model = denoiser_unwrapped.model
                    denoiser_unwrapped.model = ema_helper[0].ema_model
                    denoiser_unwrapped.model.eval()
                else:
                    logger.info("Using online (non-EMA) model for evaluation")
                    denoiser_unwrapped = eval_denoiser.module if hasattr(eval_denoiser, 'module') else eval_denoiser
                    denoiser_unwrapped.model.eval()
                
                eval_denoiser.eval()
                
                # A high epoch makes sure the prior is used, as in test.py
                if hasattr(eval_denoiser, 'set_epoch'):
                    eval_denoiser.set_epoch(999)  # Match test.py behavior
                    logger.info(f"Set validation epoch to 999 (forced) for DisplacementField evaluation (actual training epoch: {trained_epoch})")
                
                wb_dict = eval_one_epoch(
                    eval_denoiser, test_loader, cfg, trained_epoch, logger,
                    logger_iter_interval=max(logger_iter_interval // 5, 1))

                # Restore original model if we swapped to EMA
                if ema_helper is not None and len(ema_helper) > 0:
                    denoiser_unwrapped = eval_denoiser.module if hasattr(eval_denoiser, 'module') else eval_denoiser
                    denoiser_unwrapped.model = original_model
                    denoiser_unwrapped.model.train()
                
                del eval_denoiser
                torch.cuda.empty_cache()

                if rank == 0:
                    # Log to wandb
                    wb_dict = {k: v for k, v in wb_dict.items() if '-----' not in k}  # skip meaningless entries
                    eval_log_dict = {f'eval/{key}': val for key, val in wb_dict.items()}
                    eval_log_dict['epoch'] = trained_epoch
                    if wb_log is not None:
                        wb_log.log(eval_log_dict)

                    # Check best model
                    best_record_file = os.path.join(eval_output_dir, 'best_eval_record.txt')
                    map_score = _get_map_score(wb_dict)
                    best_performance, best_src_data = _update_best_model_record(best_record_file, trained_epoch, map_score)

                    if best_performance == -1 or map_score > float(best_performance):
                        ckpt_name = os.path.join(ckpt_save_dir, 'best_model')
                        save_checkpoint(checkpoint_state(denoiser, optimizer, ema_helper, cur_epoch, accumulated_iter), filename=ckpt_name)
                        logger.info(f'Save best model at epoch {trained_epoch} and mAP {map_score} to {ckpt_name}')

                        with open(best_record_file, 'a') as f:
                            print(f'best_epoch_{trained_epoch} mAP {map_score}', file=f)
                    else:
                        with open(best_record_file, 'a') as f:
                            print(f'{best_src_data[-1].strip()}', file=f)


def model_state_to_cpu(model_state):
    """Convert model state to CPU."""
    model_state_cpu = type(model_state)()
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def checkpoint_state(denoiser, optimizer=None, ema_helper=None, epoch=None, it=None):
    """Create checkpoint state dictionary."""
    optim_state = optimizer.state_dict() if optimizer is not None else None

    # Save the entire denoiser state (including prior network), not just model
    if isinstance(denoiser, torch.nn.parallel.DistributedDataParallel):
        # Get the unwrapped denoiser module
        denoiser_module = denoiser.module
        model_state = model_state_to_cpu(denoiser_module.model.state_dict())
        
        # Save prior network parameters if they exist
        if hasattr(denoiser_module, 'displacement_field') and denoiser_module.displacement_field is not None:
            if hasattr(denoiser_module.displacement_field, 'prior_network') and denoiser_module.displacement_field.prior_network is not None:
                prior_state = model_state_to_cpu(denoiser_module.displacement_field.prior_network.state_dict())
                # Prefix keys to avoid collision with model keys
                prior_state_prefixed = {f'prior_network.{k}': v for k, v in prior_state.items()}
                model_state.update(prior_state_prefixed)
    else:
        model_state = denoiser.model.state_dict()
        
        # Save prior network parameters if they exist
        if hasattr(denoiser, 'displacement_field') and denoiser.displacement_field is not None:
            if hasattr(denoiser.displacement_field, 'prior_network') and denoiser.displacement_field.prior_network is not None:
                prior_state = model_state_to_cpu(denoiser.displacement_field.prior_network.state_dict())
                # Prefix keys to avoid collision with model keys
                prior_state_prefixed = {f'prior_network.{k}': v for k, v in prior_state.items()}
                model_state.update(prior_state_prefixed)

    try:
        import flows
        version = 'flows+' + flows.__version__
    except:
        version = 'none'

    to_save = {
        'epoch': epoch, 'it': it, 'model_state': model_state, 
        'optimizer_state': optim_state, 'version': version
    }
    
    if ema_helper is not None:
        for ema in ema_helper:
            beta = ema.beta
            to_save[f'model_ema_beta_{beta:.4f}'] = ema.ema_model.state_dict()
    
    return to_save


def save_checkpoint(state, filename='checkpoint'):
    """Save checkpoint to file."""
    torch.save(state, f'{filename}.pth')
