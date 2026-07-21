import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import argparse
import datetime
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import wandb
from einops import rearrange
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .lr import linear_warmup_cosine_annealingLR
from pathlib import Path
from typing import Dict, Tuple, Optional, List

from src.models.specialist.Pretrain_ts_encoder import PPGTimeSeriesPretrainModel
from .loss import PPGWeightedMSELoss

class ExpStage1(pl.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.ts_enc_cfg = self.config['ts_config']
        self.loss_cfg = self.config['loss']
        
        self.d_model = self.ts_enc_cfg['d_model']
        self.d_state = self.ts_enc_cfg['d_state']
        self.d_conv = self.ts_enc_cfg['d_conv']
        self.d_proj = self.ts_enc_cfg['d_proj']            
        self.patch_size = self.ts_enc_cfg['patch_size']
        self.num_query_tokens = self.ts_enc_cfg['num_query_tokens']
        self.num_layers = self.ts_enc_cfg['num_layers']   
        self.num_heads = self.ts_enc_cfg['num_heads']   
        self.d_ff_dropout = self.ts_enc_cfg['d_ff_dropout']
        self.use_rope = self.ts_enc_cfg['use_rope']
        self.activation = self.ts_enc_cfg['activation']      
        self.num_features = self.ts_enc_cfg['num_features']
        self.exp_ratio = self.ts_enc_cfg['exp_ratio']
        self.target_length = self.ts_enc_cfg['target_length']
        self.mask_ratio = self.ts_enc_cfg['mask_ratio']
        self.seq_length = self.config['ppg_data']['max_seq_length']       

        self.pretrain_encoder_model = PPGTimeSeriesPretrainModel(
            d_model=self.d_model,
            d_state=self.d_state,
            d_conv=self.d_conv,
            d_proj=self.d_proj,
            patch_size=self.patch_size,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            d_ff_dropout=self.d_ff_dropout,
            use_rope=self.use_rope,
            num_features=self.num_features,
            exp_ratio=self.exp_ratio,
            target_length=self.target_length,
            mask_ratio = self.mask_ratio,
            activation=self.activation,
        )

        self.loss = PPGWeightedMSELoss(self.patch_size)
        
    def forward(self, batch_obj, batch_idx=None):
        
        x = batch_obj.x
        original_time_series = batch_obj.ori_timeseries
        orig_lens = batch_obj.orig_lens
        #masked_time_series = batch_obj.masked_time_series
        #mask_indices = batch_obj.mask_indices
        labels = batch_obj.labels

        
        outputs = self.pretrain_encoder_model(batch_obj)
        reconstructed = rearrange(outputs['reconstructed'], 'b l c -> b c l')
        mask = outputs['mask']
        #logits = outputs['logits']

        total = self.loss(reconstructed, original_time_series, mask, orig_lens)



        # Plotting logic
        if not self.training and batch_idx == 0:
            b = np.random.randint(0, x.shape[0])
            c = np.random.randint(0, x.shape[1])
    
            ori_length = orig_lens[b]
            x_true = original_time_series[b].cpu().numpy()
            x_recon = F.interpolate(reconstructed[b].unsqueeze(0), ori_length, mode='nearest').squeeze(0).squeeze(0).detach().cpu().numpy() 

            fig, ax = plt.subplots(1, 1, figsize=(10, 4))
            plt.suptitle(f'Epoch {self.current_epoch} - Sample Reconstruction')
            
            ax.plot(x_true, label='Original ($x$)', color='gray', alpha=0.5, linestyle='--')
            ax.plot(x_recon, label='Reconstructed ($x_{rec}$)', color='blue', linewidth=1.5)
                    
            ax.set_ylim(-0.5, 1.5)
            ax.set_xlabel("Time Steps")
            ax.set_ylabel("Amplitude")
            ax.legend(loc='upper right')
            plt.tight_layout()
            
            self.logger.log_image(
                key=f"reconstruction/val_sample", 
                images=[wandb.Image(fig)]
            )
            plt.close(fig)

        return total

    def training_step(self, batch_obj, batch_idx):
   
        total = self.forward(batch_obj, batch_idx)
        
        # log
        self.log('train/total_loss', total)
        #self.log('train/recon_loss', loss_dict['recon_loss'])
        #self.log('train/anom_loss', loss_dict['anom_loss'])
        #self.log('train/detection_accuracy', loss_dict['detection_acc'])
        
        return total

    @torch.no_grad()
    def validation_step(self, batch_obj, batch_idx):
        
        total = self.forward(batch_obj, batch_idx)

        # log
        self.log('val/total_loss', total, prog_bar=True)
        #self.log('val/recon_loss', loss_dict['recon_loss'])
        #self.log('val/anom_loss', loss_dict['anom_loss'])
        #self.log('val/detection_accuracy', loss_dict['detection_acc'])
        
        return total

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.config['exp_params']['lr']['stage1'])
        scheduler = linear_warmup_cosine_annealingLR(
            opt, 
            self.config['trainer_params']['max_epochs']['stage1'], 
            self.config['exp_params']['linear_warmup_rate']
        )
        return {'optimizer': opt, 'lr_scheduler': scheduler}