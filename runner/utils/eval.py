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


import _init_path
import glob
import os
import re
import time
import copy
import torch

from .tester import eval_one_epoch


def _load_ckpt_into_denoiser(denoiser, ckpt_path, dist_test, logger, ema_weight_kw='model_state'):
    """Load a checkpoint into an already-constructed denoiser (and prior net if present)."""
    device = 'CPU' if dist_test else 'GPU'
    logger.info(f'==> Loading parameters from checkpoint {ckpt_path} to {device} (ema_key={ema_weight_kw})')
    ckpt_state = torch.load(ckpt_path, map_location=torch.device('cpu') if dist_test else None)

    it, epoch, prior_network_state = denoiser.model.load_params(
        ckpt_path=ckpt_path, to_cpu=dist_test,
        ckpt_state=ckpt_state, optimizer=None, ema_model_kw=ema_weight_kw
    )
    epoch += 1  # checkpoint stores 0-indexed epoch

    # Load prior network weights if present
    if prior_network_state:
        if hasattr(denoiser, 'displacement_field') and hasattr(denoiser.displacement_field, 'prior_network'):
            prior_state_clean = {k.replace('prior_network.', ''): v for k, v in prior_network_state.items()}
            denoiser.displacement_field.prior_network.load_state_dict(prior_state_clean, strict=False)
            logger.info(f'Successfully loaded {len(prior_state_clean)} prior network parameters')
        else:
            logger.warning('Prior network weights found but displacement_field.prior_network is missing')
    return it, epoch


def eval_ensemble_ckpts(test_loader, cfg, args, logger, submission_info=None):
    """Evaluate an ensemble of the checkpoints in args.ckpt."""
    from utils.starter.network import init_network
    from .tester import eval_one_epoch_ensemble

    assert getattr(args, 'ensemble', False), 'eval_ensemble_ckpts called but args.ensemble is False'
    assert isinstance(args.ckpt, list) and len(args.ckpt) >= 2, 'Ensemble requires multiple ckpt paths'

    dist_test = cfg.OPT.DIST_TRAIN

    # Determine which weight key to use (online vs a specific EMA)
    ema_weight_kw = 'model_state'
    if args.ema_coef is not None and isinstance(args.ema_coef, list):
        # Support single EMA coefficient for ensemble; prefer non-1.0 if provided
        if len(args.ema_coef) == 1 and float(args.ema_coef[0]) != 1.0:
            ema_weight_kw = f'model_ema_beta_{float(args.ema_coef[0]):.4f}'
        elif len(args.ema_coef) == 1 and float(args.ema_coef[0]) == 1.0:
            ema_weight_kw = 'model_state'
        else:
            raise NotImplementedError('Ensemble currently supports only a single --ema_coef value')

    # Build and load each model
    denoisers = []

    def _detect_member_cfg_file(ckpt_path: str) -> str | None:
        """Return the '*_updated.yaml' path for a given checkpoint, if found."""
        if not ckpt_path or not os.path.exists(ckpt_path):
            return None
        if not ckpt_path.endswith('.pth'):
            return None

        exp_dir = os.path.abspath(os.path.join(ckpt_path, '../..'))
        yaml_candidates = glob.glob(os.path.join(exp_dir, '*.yaml'))
        yaml_candidates = [p for p in yaml_candidates if p.endswith('_updated.yaml')]
        if not yaml_candidates:
            return None
        yaml_candidates.sort()
        return yaml_candidates[0]

    def _build_member_cfg(member_cfg_file: str):
        """Load member cfg from yaml and align runtime/eval settings to the base cfg."""
        from flows.config import init_cfg, cfg_from_yaml_file

        cfg_i = init_cfg()
        cfg_from_yaml_file(member_cfg_file, cfg_i)

        # Align runtime settings (device/dist) and evaluation dataset settings with base cfg
        cfg_i.ROOT_DIR = cfg.ROOT_DIR
        cfg_i.LOCAL_RANK = cfg.LOCAL_RANK

        device = getattr(cfg, 'DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
        cfg_i.DEVICE = device
        if hasattr(cfg_i, 'MODEL_DMT'):
            cfg_i.MODEL_DMT.DEVICE = device

        # Ensure dataloader/eval share the same dataset configuration
        cfg_i.DATA_CONFIG = cfg.DATA_CONFIG

        # Keep evaluation output dirs consistent
        cfg_i.SAVE_DIR = cfg.SAVE_DIR
        cfg_i.OUTPUT_DIR_PREFIX = getattr(cfg, 'OUTPUT_DIR_PREFIX', '')

        # Align distributed runtime and batch settings
        if hasattr(cfg_i, 'OPT'):
            cfg_i.OPT.DIST_TRAIN = cfg.OPT.DIST_TRAIN
            cfg_i.OPT.TOTAL_GPUS = cfg.OPT.TOTAL_GPUS
            cfg_i.OPT.WITHOUT_SYNC_BN = cfg.OPT.WITHOUT_SYNC_BN
            cfg_i.OPT.BATCH_SIZE_PER_GPU = cfg.OPT.BATCH_SIZE_PER_GPU
            cfg_i.OPT.WORKERS = cfg.OPT.WORKERS
            if hasattr(cfg.OPT, 'EMA_COEF'):
                cfg_i.OPT.EMA_COEF = cfg.OPT.EMA_COEF

        return cfg_i

    for ckpt_path in args.ckpt:
        if getattr(args, 'ensemble_cfg_per_ckpt', False):
            member_cfg_file = _detect_member_cfg_file(ckpt_path)
            if member_cfg_file is None:
                logger.warning(
                    f"--ensemble_cfg_per_ckpt enabled but no '*_updated.yaml' found for: {ckpt_path}. "
                    f"Falling back to the base --cfg_file for this member."
                )
                model_i, denoiser_i = init_network(cfg, logger)
            else:
                cfg_i = _build_member_cfg(member_cfg_file)
                logger.info(f"[FlowS] Ensemble member cfg: {member_cfg_file}")
                model_i, denoiser_i = init_network(cfg_i, logger)
        else:
            model_i, denoiser_i = init_network(cfg, logger)

        # Ensure DisplacementField fully enabled for inference if present
        if hasattr(denoiser_i, 'use_displacement_field') and denoiser_i.use_displacement_field:
            denoiser_i.set_epoch(999)
            denoiser_i.inference_steps = getattr(args, 'num_steps', 1)

            # Override prior_tau if requested
            if getattr(args, 'prior_tau', None) is not None and denoiser_i.displacement_field is not None:
                old_tau = getattr(denoiser_i.displacement_field, 'prior_tau', 1.0)
                denoiser_i.displacement_field.prior_tau = args.prior_tau
                logger.info(f'   prior_tau override: {old_tau} → {args.prior_tau}')

        # Store inference-time hyperparameters on each denoiser
        denoiser_i._override_nms_radius = getattr(args, 'nms_radius', None)
        denoiser_i._override_score_temperature = getattr(args, 'score_temperature', None)
        denoiser_i.output_selection = args.output_selection
        denoiser_i.coverage_samples = args.coverage_samples

        it_i, epoch_i = _load_ckpt_into_denoiser(denoiser_i, ckpt_path, dist_test, logger, ema_weight_kw=ema_weight_kw)
        if torch.cuda.is_available():
            denoiser_i.cuda()
        denoiser_i.eval()
        denoisers.append(denoiser_i)
        logger.info(f'Loaded ensemble member: {os.path.basename(ckpt_path)} (epoch={epoch_i}, iter={it_i})')

    # Use a stable epoch id for logging
    epoch_id = 0

    eval_one_epoch_ensemble(
        denoisers=denoisers,
        test_loader=test_loader,
        cfg=cfg,
        epoch_id=epoch_id,
        logger=logger,
        inter_pred=args.interactive,
        flag_submission=args.submit,
        submission_info=submission_info,
        logger_iter_interval=args.logger_iter_interval,
        ensemble_max_modes=6,
        nms_radius=getattr(args, 'nms_radius', None),
        score_temperature=getattr(args, 'score_temperature', None),
        modes_per_model=getattr(args, 'modes_per_model', None),
        use_sigmoid_scores=getattr(args, 'use_sigmoid_scores', False),
        ensemble_score_norm=getattr(args, 'ensemble_score_norm', 'per_model'),
        ensemble_fusion='coverage' if args.output_selection == 'coverage' else getattr(args, 'ensemble_fusion', 'nms'),
        coverage_samples=args.coverage_samples,
    )

    # Optionally evaluate each member separately (for debugging/comparison)
    if getattr(args, 'ensemble_eval_members', False):
        logger.info('Ensemble member evaluation enabled: running metrics per checkpoint...')
        base_eval_dir = cfg.SAVE_DIR.EVAL_OUTPUT_DIR

        for mi, (ckpt_path, denoiser_i) in enumerate(zip(args.ckpt, denoisers)):
            # Derive a stable readable tag from the experiment folder (…/<exp>/ckpt/*.pth)
            exp_dir = os.path.basename(os.path.dirname(os.path.dirname(ckpt_path)))
            if not exp_dir:
                exp_dir = f'member_{mi+1}'
            member_out = os.path.join(base_eval_dir, f'member_{mi+1}_{exp_dir}')
            os.makedirs(member_out, exist_ok=True)

            logger.info(f'\n===== Evaluating ensemble member {mi+1}/{len(denoisers)}: {exp_dir} =====')
            logger.info(f'Saving member outputs to: {member_out}')

            cfg_member = copy.deepcopy(cfg)
            cfg_member.SAVE_DIR.EVAL_OUTPUT_DIR = member_out

            if torch.cuda.is_available():
                denoiser_i.cuda()
            denoiser_i.eval()

            # Note: eval_one_epoch internally forces 1-step inference for DisplacementField.
            eval_one_epoch(
                denoiser_i,
                test_loader,
                cfg_member,
                epoch_id=epoch_id,
                logger=logger,
                inter_pred=args.interactive,
                flag_submission=False,
                submission_info=None,
                logger_iter_interval=args.logger_iter_interval,
            )


def get_ema_weight_keywords(ckpt_keys, ema_coef, logger):
    """Get EMA weight keywords based on checkpoint data and EMA coefficients."""
    model_keys = [key for key in ckpt_keys if key.startswith('model_')]
    online_key = 'model_state'
    weight_keywords = [online_key]
    
    if ema_coef is None:
        logger.info('Not using EMA weight.')
    elif ema_coef == 'all':
        weight_keywords = model_keys
        logger.info('Use all possible EMA weights.')
    else:
        logger.info(f'Using EMA weight with coefficients: {ema_coef}')
        if 1.0 not in ema_coef:
            weight_keywords.remove(online_key)
        else:
            ema_coef.remove(1.0)
        
        for coef in ema_coef:
            weight_key = f'model_ema_beta_{coef:.4f}'
            assert weight_key in model_keys, f"{weight_key} not found in model data!"
            weight_keywords.append(weight_key)
    
    logger.info(f'Model weights to load: {weight_keywords}')
    return weight_keywords


def eval_single_ckpt(denoiser, test_loader, cfg, args, logger, args_ema_coef=None, submission_info=None):
    """Evaluate a single checkpoint with optional EMA variants."""
    cfg_ = copy.deepcopy(cfg)
    dist_test = cfg.OPT.DIST_TRAIN
    eval_output_dir = cfg.SAVE_DIR.EVAL_OUTPUT_DIR

    # Robustness: sanitize checkpoint path (some scripts pass a trailing comma)
    if isinstance(getattr(args, 'ckpt', None), str):
        raw_ckpt = args.ckpt
        cleaned = raw_ckpt.strip()
        if ',' in cleaned:
            parts = [p.strip() for p in cleaned.split(',') if p.strip()]
            cleaned = parts[0] if len(parts) > 0 else ''
        if cleaned != raw_ckpt:
            logger.warning(f"Sanitized args.ckpt: '{raw_ckpt}' -> '{cleaned}'")
            args.ckpt = cleaned
    
    # Load checkpoint into memory for EMA variants
    device = 'CPU' if dist_test else 'GPU'
    logger.info(f'==> Loading parameters from checkpoint {args.ckpt} to {device}')
    if not args.ckpt or not os.path.exists(args.ckpt):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.ckpt!r}. "
            "If you passed a path ending with a comma (e.g. '...pth,'), remove it."
        )
    ckpt_state = torch.load(args.ckpt, map_location=torch.device('cpu') if dist_test else None)
    
    weight_keywords = get_ema_weight_keywords(ckpt_state.keys(), args_ema_coef, logger)
    
    for weight_kw in weight_keywords:
        # Load checkpoint
        if args.ckpt is not None:
            it, epoch, prior_network_state = denoiser.model.load_params(
                ckpt_path=args.ckpt, to_cpu=dist_test, 
                ckpt_state=ckpt_state, optimizer=None, ema_model_kw=weight_kw
            )
            epoch += 1  # because the epoch is 0-indexed in the checkpoint
            
            # Load prior network weights if they exist
            if prior_network_state:
                if hasattr(denoiser, 'displacement_field') and hasattr(denoiser.displacement_field, 'prior_network'):
                    # Remove 'prior_network.' prefix from keys
                    prior_state_clean = {k.replace('prior_network.', ''): v for k, v in prior_network_state.items()}
                    denoiser.displacement_field.prior_network.load_state_dict(prior_state_clean, strict=False)
                    logger.info(f'Successfully loaded {len(prior_state_clean)} prior network parameters')
                else:
                    logger.warning(f'Prior network weights found in checkpoint but denoiser has no displacement_field.prior_network')
            else:
                logger.info('No prior network weights found in checkpoint')
        else:
            it, epoch, prior_network_state = -1, -1, None
        
        denoiser.cuda()
        logger.info(f'*************** Successfully load model (epoch={epoch}, iter={it}, EMA weight_keyword={weight_kw}) for EVALUATION *****************')
        
        # Log displacement field configuration for debugging
        if hasattr(denoiser, 'use_displacement_field') and denoiser.use_displacement_field:
            logger.info(f"Displacement field loaded for evaluation")
        
        # Setup result directory
        base_dir = os.path.basename(eval_output_dir)
        if base_dir == 'default':
            result_dir = os.path.join(base_dir, f'weight_{weight_kw}_epoch_{epoch}')
        else:
            result_dir = os.path.join(eval_output_dir, f'weight_{weight_kw}_epoch_{epoch}')
        
        os.makedirs(result_dir, exist_ok=True)
        logger.info(f'*************** Saving results to {result_dir} *****************')
        
        # Run evaluation
        cfg = copy.deepcopy(cfg_)
        cfg.SAVE_DIR.EVAL_OUTPUT_DIR = result_dir
        
        eval_one_epoch(
            denoiser, test_loader, cfg, epoch, logger,
            inter_pred=args.interactive, flag_submission=args.submit, 
            submission_info=submission_info, logger_iter_interval=args.logger_iter_interval
        )


def get_unevaluated_ckpt(ckpt_dir, record_file, start_epoch):
    """Find the next unevaluated checkpoint."""
    ckpt_files = glob.glob(os.path.join(ckpt_dir, '*checkpoint_epoch_*.pth'))
    ckpt_files.sort(key=os.path.getmtime)
    
    with open(record_file, 'r') as f:
        evaluated_epochs = {float(x.strip()) for x in f.readlines()}
    
    for ckpt_path in ckpt_files:
        match = re.search(r'checkpoint_epoch_(.*?)\.pth', ckpt_path)
        if not match or 'optim' in match.group(1):
            continue
        
        try:
            epoch_id = float(match.group(1))
        except:
            epoch_id = float(match.group(1).split('_')[0])
        
        if epoch_id not in evaluated_epochs and int(epoch_id) >= start_epoch:
            return int(epoch_id), ckpt_path
    
    return -1, None


def repeat_eval_ckpt(denoiser, test_loader, cfg, args, logger, args_ema_coef=None, submission_info=None):
    """Repeatedly evaluate checkpoints as they become available."""
    if args_ema_coef is not None:
        raise NotImplementedError('EMA checkpoint variants not supported for repeated evaluation')
    
    cfg_ = copy.deepcopy(cfg)
    dist_test = cfg.OPT.DIST_TRAIN
    eval_output_dir = cfg.SAVE_DIR.EVAL_OUTPUT_DIR
    ckpt_dir = cfg.SAVE_DIR.CKPT_DIR
    
    # Setup checkpoint record file
    record_file = os.path.join(eval_output_dir, 'eval_list_val.txt')
    open(record_file, 'a').close()  # Create file if doesn't exist
    
    total_time = 0
    wait_seconds = 10
    
    while True:
        # Find next unevaluated checkpoint
        epoch_id, ckpt_path = get_unevaluated_ckpt(ckpt_dir, record_file, args.start_epoch)
        
        if epoch_id == -1:
            # No checkpoint found, wait and retry
            if cfg.LOCAL_RANK == 0:
                progress = total_time / 60
                print(f'Wait {wait_seconds}s for next check (progress: {progress:.1f}/{args.max_waiting_mins} min): {ckpt_dir}\r', 
                      end='', flush=True)
            
            time.sleep(wait_seconds)
            total_time += wait_seconds
            
            if total_time >= args.max_waiting_mins * 60:
                break
            continue
        
        # Reset timer and evaluate checkpoint
        total_time = 0
        
        it, epoch, prior_network_state = denoiser.model.load_params(ckpt_path=ckpt_path, to_cpu=dist_test)
        
        # Load prior network weights if they exist
        if prior_network_state:
            if hasattr(denoiser, 'displacement_field') and hasattr(denoiser.displacement_field, 'prior_network'):
                # Remove 'prior_network.' prefix from keys
                prior_state_clean = {k.replace('prior_network.', ''): v for k, v in prior_network_state.items()}
                denoiser.displacement_field.prior_network.load_state_dict(prior_state_clean, strict=False)
                logger.info(f'Successfully loaded {len(prior_state_clean)} prior network parameters')
            else:
                logger.warning(f'Prior network weights found in checkpoint but denoiser has no displacement_field.prior_network')
        
        logger.info(f'*************** LOAD MODEL (epoch={epoch}, iter={it}) for EVALUATION *****************')
        denoiser.cuda()
        
        # Setup result directory and run evaluation
        result_dir = os.path.join(eval_output_dir, f'epoch_{epoch_id:02d}')
        os.makedirs(result_dir, exist_ok=True)
        
        cfg = copy.deepcopy(cfg_)
        cfg.SAVE_DIR.EVAL_OUTPUT_DIR = result_dir
        
        eval_one_epoch(
            denoiser, test_loader, cfg, epoch_id, logger,
            inter_pred=args.interactive, flag_submission=args.submit,
            submission_info=submission_info, logger_iter_interval=args.logger_iter_interval
        )
        
        # Record evaluated epoch
        with open(record_file, 'a') as f:
            f.write(f'{epoch_id}\n')
        logger.info(f'Epoch {epoch_id} has been evaluated')

