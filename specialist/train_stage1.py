import os
from pathlib import Path
from argparse import ArgumentParser
import datetime
import glob
import random
import yaml
import wandb
import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.init as init

from experiments.exp_ppg_stage1 import ExpStage1

from preprocess.preprocessing2 import PPGDataset, PretrainBatch
from preprocess.load_data2 import build_data_pipeline
from src.models.specialist.vitaldb_dataset import split_caseids


# -- VitalDB Pretrain Dataset --------------------------------------------------

class VitalDBPretrainDataset(Dataset):
    """Load VitalDB NPZ files and yield the PretrainBatch format expected by ExpStage1.

    Stage 1 is Masked Autoencoding (MAE), so no labels are needed.
    Uses the selected channel signal from the NPZ; r_peaks are passed along as metadata.
    """

    def __init__(
        self,
        npz_dir: str,
        caseids: list,
        target_length: int = 500,
        seed: int = 42,
        channel: str = 'ppg',          # 'ppg' or 'ecg' -- which NPZ signal to run MAE on
    ):
        self.npz_dir      = npz_dir
        self.target_length = target_length
        self.channel       = channel

        # collect NPZ files belonging to the given caseids
        caseid_set = set(str(c) for c in caseids)
        all_npz = glob.glob(os.path.join(npz_dir, '*.npz'))
        # filenames follow '{caseid}_w{idx}.npz'
        self.files = sorted([
            p for p in all_npz
            if os.path.basename(p).split('_w')[0] in caseid_set
               and not os.path.basename(p).endswith('_index.csv')
        ])

        random.seed(seed)
        random.shuffle(self.files)
        print(f"[VitalDBPretrainDataset] {len(self.files)} npz files "
              f"from {len(caseids)} caseids  (target_len={target_length}, channel={channel})")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            npz    = np.load(path)
            signal = npz[self.channel].astype(np.float32)   # (L,) -- ppg or ecg
            r_peaks = npz['r_peaks'].tolist() if 'r_peaks' in npz else []
        except Exception:
            signal  = np.zeros(self.target_length, dtype=np.float32)
            r_peaks = []

        # drop NaN/Inf
        signal = np.where(np.isfinite(signal), signal, 0.0).astype(np.float32)

        orig_len = len(signal)

        # min-max normalization
        sig_min, sig_max = signal.min(), signal.max()
        if sig_max > sig_min:
            signal = (signal - sig_min) / (sig_max - sig_min)

        ori_tensor = torch.from_numpy(signal)                # (L,)

        # interpolate to target_length -> (1, target_length)
        x = F.interpolate(
            ori_tensor.unsqueeze(0).unsqueeze(0),            # (1, 1, L)
            size=self.target_length,
            mode='linear',
            align_corners=False,
        ).squeeze(0)                                          # (1, target_length)

        # labels: unused by MAE, kept as zeros to satisfy the PretrainBatch field
        label = torch.zeros(orig_len, dtype=torch.float32)

        return {
            'x':              x,            # (1, target_length)
            'ori_timeseries': ori_tensor,   # (L,)
            'orig_len':       orig_len,
            'anomaly_label':  label,        # (L,) zeros
            'r_peaks':        r_peaks,
        }


def collate_fn_vitaldb_pretrain(batch: list) -> PretrainBatch:
    """Collate VitalDBPretrainDataset items into a PretrainBatch."""
    return PretrainBatch(
        x              = torch.stack([b['x'] for b in batch]),          # (B, 1, target_len)
        ori_timeseries = [b['ori_timeseries'] for b in batch],
        labels         = [b['anomaly_label']  for b in batch],
        orig_lens      = [b['orig_len']       for b in batch],
        r_peaks        = [b['r_peaks']        for b in batch],
    )

def get_root_dir():
    return Path(__file__).parent.parent
# root_dir = Path(__file__).parent.parent



def load_yaml_param_settings(yaml_fname: str):
    """
    :param yaml_fname: .yaml file that consists of hyper-parameter settings.
    """
    stream = open(yaml_fname, 'r')
    config = yaml.load(stream, Loader=yaml.FullLoader)
    return config


def load_args():
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, help="Path to the config data file.",
                        default='experiments/configs/ppg_configs.yaml')
    parser.add_argument('--gpu_device_ind', nargs='+', default=[0], type=int)
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from (e.g., specialist_stage1_last.pth)')
    parser.add_argument('--wandb_project', type=str, default='Specialist',
                        help='W&B project name (default: Specialist)')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='W&B run name (default: auto-generated)')
    parser.add_argument('--data', type=str, default='vitaldb',
                        choices=['vitaldb', 'ppg'],
                        help='training data source: vitaldb (VitalDB NPZ, default)')
    parser.add_argument('--channel', type=str, default='ppg',
                        choices=['ppg', 'ecg'],
                        help='signal channel to pretrain MAE on: ppg (default) | ecg')
    return parser.parse_args()


class DataModule(pl.LightningDataModule):
    """Build the VitalDB data pipeline."""

    def __init__(self, config, data_source: str = 'vitaldb', channel: str = 'ppg'):
        super().__init__()
        self.config      = config
        self.data_source = data_source
        self.channel     = channel

    def setup(self, stage=None):
        batch_size = self.config['trainer_params']['batch_size']['stage1']

        if self.data_source == 'vitaldb':
            # -- VitalDB NPZ ---------------------------------------------------
            vdb_cfg      = self.config.get('vitaldb_data', {})
            jsonl_dir    = vdb_cfg.get('jsonl_dir',  'outputs/llm_jsonl/windows')
            npz_dir      = vdb_cfg.get('npz_dir',    'data/vitaldb_datasets/series_data/windows')
            target_length = self.config['ppg_data']['target_length']

            train_ids, val_ids, _ = split_caseids(
                jsonl_dir  = jsonl_dir,
                val_ratio  = vdb_cfg.get('val_ratio',  0.1),
                test_ratio = vdb_cfg.get('test_ratio', 0.1),
                seed       = vdb_cfg.get('seed', 42),
            )

            train_ds = VitalDBPretrainDataset(npz_dir, train_ids, target_length, channel=self.channel)
            val_ds   = VitalDBPretrainDataset(npz_dir, val_ids,   target_length, channel=self.channel)

            nw = vdb_cfg.get('num_workers', 8)   # dataloader workers per rank
            self.train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True,
                collate_fn=collate_fn_vitaldb_pretrain,
                num_workers=nw, pin_memory=True,
                persistent_workers=True, prefetch_factor=4,
            )
            self.val_loader = DataLoader(
                val_ds, batch_size=batch_size, shuffle=False,
                collate_fn=collate_fn_vitaldb_pretrain,
                num_workers=max(2, nw // 2), pin_memory=True,
                persistent_workers=True, prefetch_factor=4,
            )

        else:
            # -- generic PPG series pipeline -----------------------------------
            self.train_loader = build_data_pipeline(self.config, batch_size, kind='train')
            self.val_loader   = build_data_pipeline(self.config, batch_size, kind='valid')

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader



def train_stage1(config: dict,
                 datamodule: pl.LightningDataModule,      
                 gpu_device_ind: list,
                 checkpoint_path: str = None,
                ) -> pl.Trainer:
    
    project_name = args.wandb_project
    run_name = args.wandb_run_name
    train_exp = ExpStage1(config)

    n_trainable_params = sum(p.numel() for p in train_exp.parameters() if p.requires_grad)
    extra_config = {'n_trainable_params': n_trainable_params, 'gpu_device_ind': args.gpu_device_ind}
    wandb_logger = WandbLogger(project=project_name, name=run_name, log_model=False, config={**config, **extra_config})


    

    checkpoint_callback = ModelCheckpoint(
        dirpath=f'saved_models/stage1_{args.channel}/',   # per-channel dir
        filename=f'{args.channel}_axis_stage1_{{epoch:02d}}-{{val/loss:.4f}}',
        monitor='val/total_loss',
        mode='min',                       
        save_top_k=1,                     
        save_last=True,                    
    )
    '''
    patience = config.get('stage1_early_stopping_patience', 1000) 
    early_stopping_callback = EarlyStopping(
        monitor='val/total_loss',  
        patience=patience,          
        verbose=True,
        mode='min',           
    )
    '''


    trainer = pl.Trainer(
        logger=wandb_logger,
        enable_checkpointing=True,        
        callbacks=[
            LearningRateMonitor(logging_interval='step'), 
            #early_stopping_callback, 
            checkpoint_callback           
        ],
        max_epochs=config['trainer_params']['max_epochs']['stage1'],
        devices=args.gpu_device_ind,
        accelerator="gpu",
        precision="bf16-mixed",
        strategy='ddp_find_unused_parameters_true' if len(args.gpu_device_ind) > 1 else "auto",
        val_check_interval=config['trainer_params']['val_check_interval']['stage1'],
        check_val_every_n_epoch=None,
    )

    trainer.fit(
        train_exp,
        datamodule=datamodule,
        ckpt_path=checkpoint_path 
    )
    
    return trainer

if __name__ == '__main__':
    args = load_args()
    config = load_yaml_param_settings(args.config)

    datamodule = DataModule(config, data_source=args.data, channel=args.channel)
    datamodule.setup()

    trainer = train_stage1(
        config=config,
        datamodule=datamodule,
        gpu_device_ind=args.gpu_device_ind,
        checkpoint_path=args.resume, 
    )

    print(f"Best model path: {trainer.checkpoint_callback.best_model_path}")
    print(f"Best model score: {trainer.checkpoint_callback.best_model_score}")

    timestamp = datetime.datetime.now().strftime("%m_%d_%H_%M")
    checkpoint_path = f'saved_models/{args.channel}_pretrained_{timestamp}.ckpt'
    trainer.save_checkpoint(checkpoint_path)
    
    wandb.finish()