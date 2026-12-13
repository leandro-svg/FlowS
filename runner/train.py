# Copyright (c) 2025-present, Leandro Di Bella.
# Copyright (c) 2025-present, Qi Yan.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# The compiled attention operators give NaN gradients on H100/H200 (sm_90), so use the
# PyTorch version there. Must be set before importing flows. MTR_ATTN_PURE_PYTHON=0 disables it.
import os
if 'MTR_ATTN_PURE_PYTHON' not in os.environ:
    try:
        # Check the GPU generation
        import torch as _torch
        if _torch.cuda.is_available():
            cc = _torch.cuda.get_device_capability(0)
            if cc[0] >= 9:  # Hopper sm_90 or newer
                os.environ['MTR_ATTN_PURE_PYTHON'] = '1'
                print(f"Detected sm_{cc[0]}{cc[1]} — auto-enabling MTR_ATTN_PURE_PYTHON=1", flush=True)
        del _torch
    except Exception:
        pass

import torch


from waymo_open_dataset.metrics.ops import py_metrics_ops
from utils.starter.config_parser import init_basics
from utils.starter.data import init_dataloader
from utils.starter.network import init_network, init_optimizer, init_ema_helper, load_checkpoint, init_scheduler
from utils.eval import repeat_eval_ckpt
from utils.trainer import train_model


def main():
    """
    Main function.
    """

    """Init"""
    args, cfg, logger, wb_log = init_basics()

    """build dataloader"""
    _, train_loader, train_sampler, _, test_loader, _ = init_dataloader(cfg, logger)


    """build model"""
    model, denoiser = init_network(cfg, logger)

    """build optimizer"""
    # The optimizer also needs the parameters of the displacement field
    if hasattr(denoiser, 'use_displacement_field') and denoiser.use_displacement_field:
        # Get model parameters
        model_params = list(model.parameters())
        
        # Denoiser parameters that are not in the model
        denoiser_specific_params = []
        displacement_param_names = []
        for name, param in denoiser.named_parameters():
            # Skip model parameters (stored as self.model in FlowMatcher)
            if not name.startswith('model.'):
                denoiser_specific_params.append(param)
                displacement_param_names.append(name)
                # Ensure parameters require gradients
                param.requires_grad_(True)
        
        all_params = model_params + denoiser_specific_params
        
        # Debug parameter counts
        model_param_count = sum(p.numel() for p in model_params)
        denoiser_param_count = sum(p.numel() for p in denoiser_specific_params)
        logger.info(f"Model parameters: {model_param_count:,}")
        logger.info(f"Denoiser-specific parameters (displacement): {denoiser_param_count:,}")
        logger.info(f"Total optimizer parameters: {model_param_count + denoiser_param_count:,}")
        logger.info(f"Displacement field parameter names: {displacement_param_names}")
        
        # Create optimizer with proper parameter grouping
        optimizer = torch.optim.AdamW([
            {'params': model_params, 'lr': cfg.OPT.LR, 'weight_decay': cfg.OPT.get('WEIGHT_DECAY', 0)},
            {'params': denoiser_specific_params, 'lr': cfg.OPT.LR * 0.1, 'weight_decay': cfg.OPT.get('WEIGHT_DECAY', 0) * 0.1}  # Lower LR for displacement components initially
        ])
        logger.info(f"Created optimizer with model + displacement parameters (separate param groups)")
        
        # Note: Will force displacement training after distributed training setup
    else:
        # Standard training - just model parameters
        optimizer = init_optimizer(model, cfg.OPT)
        logger.info(f"Created standard optimizer with model parameters only")
    
    ema_helper = init_ema_helper(model, cfg.OPT, logger)


    """load model checkpoint"""
    result = load_checkpoint(model, optimizer, ema_helper, logger, 
                            ckpt_path=args.ckpt, ckpt_dir=cfg.SAVE_DIR.CKPT_DIR)
    
    # Handle new return value (now includes pending_prior_state)
    if len(result) == 4:
        it, start_epoch, last_epoch, pending_prior_state = result
    else:
        # Backward compatibility
        it, start_epoch, last_epoch = result
        pending_prior_state = None
    
    # Load prior network parameters if they were found in checkpoint
    if pending_prior_state is not None:
        logger.info(f"Loading prior network parameters from checkpoint...")
        # At this point, denoiser is NOT yet wrapped in DDP, so use it directly
        denoiser_to_check = denoiser
        
        if hasattr(denoiser_to_check, 'displacement_field') and denoiser_to_check.displacement_field is not None:
            if hasattr(denoiser_to_check.displacement_field, 'prior_network') and denoiser_to_check.displacement_field.prior_network is not None:
                # Remove 'prior_network.' prefix from keys
                prior_state_clean = {k.replace('prior_network.', ''): v for k, v in pending_prior_state.items()}
                
                try:
                    denoiser_to_check.displacement_field.prior_network.load_state_dict(prior_state_clean, strict=False)
                    logger.info(f"Successfully loaded {len(prior_state_clean)} prior network parameters")
                except Exception as e:
                    logger.warning(f"Failed to load prior network parameters: {e}")
            else:
                logger.warning(f"Prior network not found in denoiser, but checkpoint had prior parameters!")
        else:
            logger.warning(f"DisplacementField not found in denoiser, but checkpoint had prior parameters!")
    else:
        logger.info(f"No prior network parameters found in checkpoint (training from scratch or old checkpoint)")
    
    # Add prior network parameters to optimizer if missing
    if hasattr(denoiser, 'use_displacement_field') and denoiser.use_displacement_field:
        # Check if prior network exists and has parameters
        denoiser_to_check = denoiser
        if hasattr(denoiser_to_check, 'displacement_field') and denoiser_to_check.displacement_field:
            if hasattr(denoiser_to_check.displacement_field, 'prior_network') and denoiser_to_check.displacement_field.prior_network:
                prior_params = list(denoiser_to_check.displacement_field.prior_network.parameters())
                prior_param_count = sum(p.numel() for p in prior_params)
                
                # Check if prior network parameters are in optimizer
                opt_param_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
                missing_prior_params = [p for p in prior_params if id(p) not in opt_param_ids]
                
                if missing_prior_params:
                    logger.info(f"Prior network has {prior_param_count:,} parameters but they're NOT in optimizer!")
                    logger.info(f"Adding {len(missing_prior_params)} prior network parameters to optimizer...")
                    
                    # Add new parameter group for prior network
                    optimizer.add_param_group({
                        'params': missing_prior_params,
                        'lr': cfg.OPT.LR,
                        'weight_decay': cfg.OPT.get('WEIGHT_DECAY', 0)
                    })
                    
                    logger.info(f"Prior network parameters added to optimizer (param group {len(optimizer.param_groups)-1})")
                    logger.info(f"   Total optimizer params now: {sum(sum(p.numel() for p in g['params']) for g in optimizer.param_groups):,}")
                else:
                    logger.info(f"Prior network parameters ({prior_param_count:,}) already in optimizer")
            else:
                logger.info(f"Prior network not found or is None")
        else:
            logger.info(f"DisplacementField not found or is None")
    else:
        logger.info(f"Denoiser is not using displacement field")
    
    # Override learning rate for fine-tuning if specified
    if args.finetune_lr is not None:
        logger.info(f"Fine-tuning mode: Overriding learning rate to {args.finetune_lr}")
        for param_group in optimizer.param_groups:
            param_group['lr'] = args.finetune_lr
        # Reset last_epoch to -1 so scheduler starts fresh
        last_epoch = -1
        logger.info(f"   Reset scheduler state (last_epoch={last_epoch})")
        logger.info(f"   All optimizer param groups set to lr={args.finetune_lr}")
    elif args.ckpt is not None:
        logger.info(f"Resuming from checkpoint with scheduler state (last_epoch={last_epoch})")
        logger.info(f"   Current learning rates: {[pg['lr'] for pg in optimizer.param_groups]}")
    

    """build scheduler"""
    # build after loading ckpt since the optimizer may be changed
    scheduler = init_scheduler(optimizer, cfg.OPT, total_epochs=cfg.OPT.NUM_EPOCHS - start_epoch,
                               total_iters_each_epoch=len(train_loader), last_epoch=last_epoch)


    """adapt to distributed training"""
    if cfg.OPT.DIST_TRAIN:
        denoiser = torch.nn.parallel.DistributedDataParallel(denoiser, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()],
                                                              find_unused_parameters=True)
        logger.info("Model wrapped with DistributedDataParallel")

    # Train the displacement field from epoch 0
    denoiser_to_force = denoiser.module if cfg.OPT.DIST_TRAIN else denoiser
    if hasattr(denoiser_to_force, 'use_displacement_field') and denoiser_to_force.use_displacement_field:
        if hasattr(denoiser_to_force, 'displacement_field') and denoiser_to_force.displacement_field:
            denoiser_to_force.displacement_field.warmup_epochs = 0
            denoiser_to_force.displacement_field.displacement_enabled = True
            denoiser_to_force.displacement_field._force_enabled = True  # Add permanent override flag
            logger.info("Displacement field training starts at epoch 0 (warmup skipped)")

    # VERIFICATION: Check optimizer parameter coverage
    logger.info("="*80)
    logger.info("OPTIMIZER PARAMETER VERIFICATION")
    logger.info("="*80)
    
    # Count parameters by component
    param_groups = {}
    total_params = 0
    for name, param in denoiser_to_force.named_parameters():
        component = name.split('.')[0]
        if component not in param_groups:
            param_groups[component] = {'count': 0, 'params': 0}
        param_groups[component]['count'] += 1
        param_groups[component]['params'] += param.numel()
        total_params += param.numel()
    
    logger.info(f"Parameters available in denoiser.named_parameters():")
    for component, info in sorted(param_groups.items()):
        logger.info(f"  {component:25s}: {info['count']:4d} tensors, {info['params']:12,d} parameters")
    logger.info(f"  {'TOTAL':25s}: {sum(v['count'] for v in param_groups.values()):4d} tensors, {total_params:12,d} parameters")
    
    # Check optimizer parameter groups
    opt_param_count = sum(sum(p.numel() for p in group['params']) for group in optimizer.param_groups)
    logger.info(f"\nParameters in optimizer: {opt_param_count:,}")
    logger.info(f"   Optimizer param groups: {len(optimizer.param_groups)}")
    for i, group in enumerate(optimizer.param_groups):
        group_size = sum(p.numel() for p in group['params'])
        logger.info(f"   Group {i}: {len(group['params'])} tensors, {group_size:,} parameters, lr={group['lr']}")
    
    
    logger.info("="*80)


    """initial evaluation on checkpoint"""
    if args.ckpt is not None:
        logger.info('**********************Start initial evaluation on checkpoint %s**********************' % args.ckpt)
        # Save original eval settings
        original_sample_interval = cfg.DATA_CONFIG.SAMPLE_INTERVAL.eval
        args.start_epoch = max(args.epochs, 0) 
        args.interactive = False                    # do not run interactive evaluation
        args.submit = False                         # do not generate submission files
        # Use faster evaluation for initial check (can be adjusted)
        cfg.DATA_CONFIG.SAMPLE_INTERVAL.eval = 5  # Sample every 5th validation sample for speed
        
        # Run evaluation on the loaded checkpoint
        repeat_eval_ckpt(denoiser.module if cfg.OPT.DIST_TRAIN else denoiser, test_loader, cfg, args, logger, 
                         args_ema_coef=None)
        
        # Restore original evaluation settings
        cfg.DATA_CONFIG.SAMPLE_INTERVAL.eval = original_sample_interval
        logger.info('**********************End initial evaluation**********************')


    """start training"""
    logger.info('**********************Start training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    train_model(denoiser, optimizer, scheduler, train_loader, ema_helper, cfg,
                start_epoch, it, logger, wb_log, 
                train_sampler=train_sampler, test_loader=test_loader,
                ckpt_save_interval=args.ckpt_save_interval, ckpt_save_time_interval=args.ckpt_save_time_interval,
                max_ckpt_save_num=args.max_ckpt_save_num, logger_iter_interval=args.logger_iter_interval)

    logger.info('**********************End training %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


    """start evaluation"""
    logger.info('**********************Start evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    # tweak eval settings#
    args.start_epoch = max(args.epochs, 0)      # Only evaluate the last 10 epochs
    cfg.DATA_CONFIG.SAMPLE_INTERVAL.eval = 1     # Evaluate all samples
    args.interactive = False                    # do not run interactive evaluation
    args.submit = False                         # do not generate submission files
    repeat_eval_ckpt(denoiser.module if cfg.OPT.DIST_TRAIN else denoiser, test_loader, cfg, args, logger, 
                     args_ema_coef=None)

    logger.info('**********************End evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()
