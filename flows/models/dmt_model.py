# Copyright (c) 2025-present, Leandro Di Bella.
# Copyright (c) 2025-present, Qi Yan.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import os
import torch
import torch.nn as nn

from flows.models import MTREncoder, DenoisingDecoder
from flows.utils.common_utils import register_module_to_params_dict


class DenoisingMotionTransformer(nn.Module):
    def __init__(self, config, logger):
        super().__init__()

        # init
        self.config = config

        self.model_cfg = config.MODEL_DMT
        self.model_cfg.CONTEXT_ENCODER.DEVICE = config.DEVICE
        self.model_cfg.DMT.DEVICE = config.DEVICE

        self.model_cfg.DMT.CONTEXT_D_MODEL = self.model_cfg.CONTEXT_ENCODER.D_MODEL

        self.ctc_loss = self.model_cfg.DENOISING.CTC_LOSS

        self.logger = logger

        
        self.context_encoder = MTREncoder(self.model_cfg.CONTEXT_ENCODER)

        self.denoising_decoder = DenoisingDecoder(
            model_cfg=self.model_cfg.DMT, 
            denoising_cfg=self.model_cfg.DENOISING,
            logger=logger, 
            data_rescale=config.DATA_CONFIG.DATA_RESCALE,
        )

        self.params_dict = {}
        self.register_module_to_params_dict = lambda module, name: register_module_to_params_dict(self.params_dict, module, name)
        self.count_model_params()


    def count_model_params(self):
        """
        Count the number of trainable parameters in the model.
        """
        self.logger.info("===== Enhanced DMT model parameters breakdown =====")
        params_total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        self.register_module_to_params_dict(self.context_encoder, 'MTR_encoder')
        self.register_module_to_params_dict(self.denoising_decoder, 'enhanced_denoising_decoder')
        

        params_other = params_total - sum(self.params_dict.values())
        self.params_dict = {'total': params_total, **self.params_dict}
        self.params_dict = {**self.params_dict, 'other': params_other}
        
        for nm, p in self.params_dict.items():
            self.logger.info("#params for {:40}: {:,}".format(nm, p))

        self.logger.info("===== Enhanced DMT model parameters breakdown =====")

    def forward(self, batch_dict, disp_dict=None, wb_dict=None, flag_sample=False):
        """Forward pass. With flag_sample the model is used for inference."""

        if self.training:
            skip_ctc_check = batch_dict.get('skip_ctc_check', False)
            flag_ctc_s1 = False
            flag_ctc_s2 = False
            if self.ctc_loss and not skip_ctc_check:
                flag_ctc_s1 = 'denoiser_dict_ctc_1' in batch_dict and 'denoiser_dict_ctc_2' not in batch_dict
                flag_ctc_s2 = 'denoiser_dict_ctc_1' in batch_dict and 'denoiser_dict_ctc_2' in batch_dict
                assert flag_ctc_s1 or flag_ctc_s2, 'CTC loss is not properly set'
        
            """context encoder"""
            # Stage 3 reuses the encoder output of stage 1
            displacement_stage_active = batch_dict.get('displacement_stage_active', False)
            if (self.ctc_loss and flag_ctc_s2) or displacement_stage_active:
                assert 'encoder_output' in batch_dict, 'encoder_output is not found in batch_dict'
            else:
                batch_dict = self.context_encoder(batch_dict)       # batch dict is updated with new outputs
            
            """denoising decoder"""
            batch_dict = self.denoising_decoder(batch_dict)         # batch dict is updated with new outputs

            """compute loss"""
            loss_denoiser_reg, loss_denoiser_cls = self.denoising_decoder.get_loss(batch_dict, disp_dict, wb_dict)
            
            return loss_denoiser_reg, loss_denoiser_cls, batch_dict

        else:
            flag_run_encoder_net = 'encoder_output' not in batch_dict

            """context encoder"""
            if flag_run_encoder_net:
                batch_dict = self.context_encoder(batch_dict)           # batch dict is updated with new outputs
            
            """denoising decoder"""
            # Decoder
            batch_dict = self.denoising_decoder(batch_dict)             # batch dict is updated with new outputs

            return batch_dict
    
    def load_params(self, ckpt_path, to_cpu=True, ckpt_state=None, optimizer=None, ema_model_kw=None, ema_helper=None):
        """
        Helper to load model parameters, optimizer states, and EMA model states from a checkpoint.
        """
        # init and load checkpoint into memory
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError
        
        if ckpt_state is not None:
            self.logger.info('==> Loading parameters from in-memory checkpoint dict...')
            checkpoint = ckpt_state
        else:
            self.logger.info('==> Loading parameters from checkpoint %s to %s' % (ckpt_path, 'CPU' if to_cpu else 'GPU'))
            loc_type = torch.device('cpu') if to_cpu else None
            checkpoint = torch.load(ckpt_path, map_location=loc_type)

        epoch = checkpoint.get('epoch', -1)
        it = checkpoint.get('it', 0.0)
        version = checkpoint.get("version", None)

        if version is not None:
            self.logger.info('==> Checkpoint trained from version: %s' % version)

        # load EMA model if needed
        if ema_model_kw is not None:
            assert ema_model_kw in checkpoint, f'key {ema_model_kw} not found in checkpoint'
            loaded_model_state = checkpoint[ema_model_kw]
            self.logger.info(f'==> Loading EMA model with key {ema_model_kw} from checkpoint')
        else:
            loaded_model_state = checkpoint['model_state']

        # check the keys in the checkpoint
        self.logger.info(f'The number of in-memory ckpt keys: {len(loaded_model_state)}')
        cur_model_state = self.state_dict()
        loaded_model_state_filtered = {}
        prior_network_state = {}  # Separate prior network parameters
        
        for key, val in loaded_model_state.items():
            # Separate prior network parameters (they have 'prior_network.' prefix)
            if key.startswith('prior_network.'):
                prior_network_state[key] = val
                continue
                
            if key in cur_model_state and loaded_model_state[key].shape == cur_model_state[key].shape:
                loaded_model_state_filtered[key] = val
            else:
                if key not in cur_model_state:
                    self.logger.info(f'Ignore key in disk (not found in model): {key}, shape={val.shape}')
                else:
                    self.logger.info(f'Ignore key in disk (shape does not match): {key}, load_shape={val.shape}, model_shape={cur_model_state[key].shape}')

        # Load the main model weights
        self.logger.info(f'Loading {len(loaded_model_state_filtered)} / {len(loaded_model_state)} checkpoint keys into model')
        self.load_state_dict(loaded_model_state_filtered, strict=False)
        self.logger.info('==> Done loading model state')
        
        # The caller loads the prior weights into denoiser.displacement_field.prior_network
        if prior_network_state:
            self.logger.info(f'Found {len(prior_network_state)} prior network parameters in checkpoint')

        if optimizer is not None:
            self.logger.info('==> Loading optimizer parameters from checkpoint %s to %s' % (ckpt_path, 'CPU' if to_cpu else 'GPU'))
            try:
                optimizer.load_state_dict(checkpoint['optimizer_state'])
                self.logger.info('==> Done loading optimizer state')
            except (ValueError, KeyError) as e:
                # The parameters changed since the checkpoint: use a fresh optimizer state
                self.logger.warning(f'==> Optimizer state mismatch ({e}); starting with a fresh optimizer.')
                # Reset to "start from epoch 0" semantics since optimizer momentum is gone.
                it = 0
                epoch = 0

        if ema_helper is not None:
            for ema_wrapper in ema_helper:
                beta = ema_wrapper.beta
                ema_key = 'model_ema_beta_{:.4f}'.format(beta)
                if ema_key in checkpoint:
                    self.logger.info('==> Loading EMA model with beta = %.4f from checkpoint %s to %s' % (beta, ckpt_path, 'CPU' if to_cpu else 'GPU'))
                    ema_wrapper.ema_model.load_state_dict(checkpoint[ema_key], strict=True)
                else:
                    # No matching EMA weights in the checkpoint: start from the loaded weights
                    self.logger.info('==> No %s in ckpt; initializing EMA model from online weights.' % ema_key)
                    ema_wrapper.ema_model.load_state_dict(self.state_dict(), strict=False)
            self.logger.info('==> Done loading EMA model')

        # Return pending prior state so caller can load it
        return it, epoch, prior_network_state if prior_network_state else None
