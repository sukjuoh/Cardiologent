import datetime
import itertools
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import random
import numpy as np
from typing import Tuple, List, Dict, Any, Union, Optional
from dataclasses import dataclass
from .ts_encoder_bi_bias import TimeSeriesEncoder
from .timemae import TimeMAE

import warnings
warnings.filterwarnings("ignore")


class PPGTimeSeriesPretrainModel(nn.Module):
    """PPG Time Series Encoder with masked reconstruction and arrhythmia detection."""

    def __init__(self, d_model, d_state, d_conv, d_proj, patch_size, num_layers, num_heads, d_ff_dropout, use_rope, num_features, exp_ratio, target_length, mask_ratio, activation):
        super().__init__()
        
        self.d_proj = d_proj        
        self.num_features=num_features
        self.patch_size=patch_size
        self.target_length=target_length
        self.mask_ratio = mask_ratio

        self.ts_encoder = TimeMAE(
            d_model=d_model,
            d_proj=d_proj,
            patch_size=patch_size,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff_dropout=d_ff_dropout,
            num_features=num_features,
            target_length=target_length,
            mask_ratio = mask_ratio,
            activation=activation            
        )

        self.reconstruction_head = nn.Sequential(
            nn.Linear(d_proj, d_proj * 4),
            nn.GELU(),
            nn.Dropout(d_ff_dropout),
            nn.Linear(d_proj * 4, d_proj * 4),
            nn.GELU(),
            nn.Dropout(d_ff_dropout),
            nn.Linear(d_proj * 4, 1)  # (B, seq_len, num_features, 1)
        )

    def forward(self, batch_obj:dict, attention_mask: Optional[torch.Tensor] = None):
        #original_time_series = batch_obj.time_series
        #masked_time_series = batch_obj.masked_time_series

        x = batch_obj.x

        #mask = attention_mask

        """Forward pass through the encoder."""
        recon_embeddings, mask = self.ts_encoder(x)

        #recon_embeddings = self.ts_encoder(original_time_series, mask)
        #anom_embeddings = self.ts_encoder(masked_time_series, mask)
        
        #reconstruction
        recon_embeddings = recon_embeddings.squeeze(2)
        reconstructed = self.reconstruction_head(recon_embeddings)

        return {
            'recon_embeddings': recon_embeddings,
            #'anom_embeddings': anom_embeddings,
            'reconstructed': reconstructed,
            'mask': mask
            #'logits': logits
        }

    def get_local_embeddings(self, batch_obj:dict, attention_mask: Optional[torch.Tensor] = None):

        target_len = self.target_length
        # signals are variable length -> resample each to target_len before stacking (enables batch>1).
        # (plain torch.stack fails on unequal lengths); uniform resample, same as stage1.
        chunks = []
        for s in batch_obj.ori_timeseries:
            s = s.reshape(1, 1, -1).float()                       # (1, 1, L)
            if s.shape[-1] != target_len:
                s = torch.nn.functional.interpolate(
                    s, size=target_len, mode='linear', align_corners=False)
            chunks.append(s)
        x = torch.cat(chunks, dim=0)                              # (B, 1, target_len)
        # cast input to the encoder parameter dtype (loader signals are fp32).
        x = x.to(dtype=next(self.ts_encoder.parameters()).dtype)
        # MAE downstream: use encoder patch tokens directly, no masking/decoder.
        local_embeddings = self.ts_encoder.encode(x)   # (B, num_patches, d_model)
        return local_embeddings