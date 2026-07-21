import os
import random
from pathlib import Path
from argparse import ArgumentParser
import datetime
import yaml
import wandb
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader
from pathlib import Path
import torch.nn as nn
import torch.nn.init as init
from pytorch_lightning.callbacks import EarlyStopping

from experiments.exp_ppg_stage2 import ExpStage2

from src.models.specialist.vitaldb_dataset import (
    VitalDBArrhythmiaDataset,
    collate_fn_vitaldb,
    split_caseids,
)

def get_root_dir():
    return Path(__file__).parent.parent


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
                        help='Path to checkpoint to resume from (e.g., specialist_stage2_last.pth)')
    parser.add_argument('--wandb_project', type=str, default='Specialist_LLM',
                        help='W&B project name (default: Specialist)')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='W&B run name (default: auto-generated)')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='W&B entity (username or team name)')
    parser.add_argument('--modality', choices=['ppg', 'ecg'], default='ppg',
                        help='ppg | ecg -- selects channel, prompt, data, and encoder')
    parser.add_argument('--encoder', type=str, default=None,
                        help='stage1 encoder ckpt path (overrides config pretrained_tsmodel_path)')
    parser.add_argument('--strategy', choices=['ddp', 'fsdp'], default='ddp',
                        help='ddp (ample memory) | fsdp (shards the 7B model)')
    parser.add_argument('--grad_ckpt', action='store_true',
                        help='gradient checkpointing (lowers activation memory; recommended with FSDP)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers (raise for ECG: R-peak detection is CPU-heavy)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='per-GPU batch (overrides config)')
    parser.add_argument('--max_steps', type=int, default=None,
                        help='total iters (overrides config); scale down when batch grows')
    return parser.parse_args()

class DataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def setup(self, stage=None):
        cfg        = self.config.get('vitaldb_data', {})
        batch_size = self.config['trainer_params']['batch_size']['stage2']

        train_ids, val_ids, _ = split_caseids(
            jsonl_dir  = cfg.get('jsonl_dir',  'outputs/llm_jsonl/windows'),
            val_ratio  = cfg.get('val_ratio',  0.1),
            test_ratio = cfg.get('test_ratio', 0.1),
            seed       = cfg.get('seed',       42),
        )

        ds_kwargs = dict(
            jsonl_dir      = cfg.get('jsonl_dir', 'outputs/llm_jsonl/windows'),
            npz_dir        = cfg.get('npz_dir',   'data/vitaldb_datasets/series_data/windows'),
            max_per_caseid = cfg.get('max_per_caseid', None),
            channel        = cfg.get('channel', 'ppg'),
            image_dir      = cfg.get('image_dir', None),
            cache_dir      = cfg.get('cache_dir', None),
        )

        train_ds = VitalDBArrhythmiaDataset(caseids=train_ids, **ds_kwargs)
        val_ds   = VitalDBArrhythmiaDataset(caseids=val_ids,   **ds_kwargs)

        print(f"[DataModule] train={len(train_ds)} samples ({len(train_ids)} caseids), "
              f"val={len(val_ds)} samples ({len(val_ids)} caseids)")

        # num_workers keeps the GPU fed; ECG (per-sample R-peak detection) needs more.
        # persistent_workers + prefetch keep the input pipeline saturated.
        nw = int(cfg.get('num_workers', 4))
        dl_extra = dict(persistent_workers=True, prefetch_factor=4) if nw > 0 else {}
        self.train_loader = DataLoader(
            train_ds,
            batch_size  = batch_size,
            shuffle     = True,
            collate_fn  = collate_fn_vitaldb,
            num_workers = nw,
            pin_memory  = True,
            **dl_extra,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size  = batch_size,
            shuffle     = False,
            collate_fn  = collate_fn_vitaldb,
            num_workers = nw,
            pin_memory  = True,
            **dl_extra,
        )

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader



def train_stage2(config: dict,
                 datamodule: pl.LightningDataModule,      
                 gpu_device_ind: list,
                 checkpoint_path: str = None,
                ) -> pl.Trainer:
    
    project_name = args.wandb_project
    run_name = args.wandb_run_name
    entity = args.wandb_entity
    train_exp = ExpStage2(config)

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # A previous run produced a "best" checkpoint whose weights were NaN
        # from the very first validation (PL's ModelCheckpoint saves the
        # first checkpoint unconditionally even if the monitored metric is
        # NaN, and a NaN metric can never be "improved upon" afterwards).
        # Loading such a checkpoint poisons every forward pass with NaN, so
        # detect it up front and fall back to a completely fresh start.
        nan_keys = [k for k, v in ckpt['state_dict'].items()
                    if torch.is_tensor(v) and v.dtype.is_floating_point
                    and not torch.isfinite(v).all()]
        if nan_keys:
            print(f"[*] '{checkpoint_path}' contains NaN/Inf values in "
                  f"{len(nan_keys)} tensor(s) (e.g. '{nan_keys[0]}'); "
                  f"refusing to load it and starting completely fresh instead.")
            checkpoint_path = None
        elif 'optimizer_states' not in ckpt:
            print(f"[*] '{checkpoint_path}' has no optimizer state "
                  f"(epoch={ckpt.get('epoch')}, global_step={ckpt.get('global_step')}); "
                  f"loading model weights only and starting a fresh optimizer/scheduler.")
            # bf16-mixed training requires float32 parameters; checkpoint may be saved in bf16
            state_dict_fp32 = {k: v.float() if v.is_floating_point() else v
                               for k, v in ckpt['state_dict'].items()}
            train_exp.load_state_dict(state_dict_fp32)
            checkpoint_path = None
        del ckpt

    n_trainable_params = sum(p.numel() for p in train_exp.parameters() if p.requires_grad)
    extra_config = {'n_trainable_params': n_trainable_params, 'gpu_device_ind': args.gpu_device_ind}
    wandb_logger = WandbLogger(project=project_name, name=run_name, entity=entity, log_model=False, config={**config, **extra_config})

    checkpoint_callback = ModelCheckpoint(
        dirpath='saved_models/',
        filename=f'{args.modality}LLM_llava_7B_best',
        monitor='val/loss',
        mode='min',
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
    )

    # gradient checkpointing (lowers activation memory) on the LLaVA language model
    if getattr(args, 'grad_ckpt', False):
        try:
            train_exp.model.specialist.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
            print("[*] gradient checkpointing enabled")
        except Exception as e:
            print(f"[!] gradient checkpointing failed: {e}")

    # strategy: ddp (ample memory) | fsdp (shards the 7B model)
    if args.strategy == 'fsdp':
        from pytorch_lightning.strategies import FSDPStrategy
        try:
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer
            wrap = {LlamaDecoderLayer}
        except Exception:
            wrap = None
        strategy = FSDPStrategy(
            auto_wrap_policy=wrap,
            sharding_strategy="FULL_SHARD",
            use_orig_params=True,   # required for mixed frozen(encoder)+trainable params
            state_dict_type="full",
        )
        print("[*] FSDP FULL_SHARD")
    else:
        strategy = 'ddp_find_unused_parameters_true' if len(gpu_device_ind) > 1 else "auto"

    trainer = pl.Trainer(
        logger=wandb_logger,
        enable_checkpointing=True,
        callbacks=[
            LearningRateMonitor(logging_interval='step'),
            checkpoint_callback
        ],
        precision="bf16-mixed",
        max_steps=config['trainer_params']['max_steps']['stage2'],  # iteration-based
        max_epochs=-1,                                              # no epoch cap
        devices=gpu_device_ind,
        accelerator="gpu",
        strategy=strategy,
        val_check_interval=config['trainer_params']['val_check_interval']['stage2'],
        check_val_every_n_epoch=None,
    )

    trainer.fit(
        train_exp,
        datamodule=datamodule,
        ckpt_path=checkpoint_path
    )
    
    print(f"[*] Training finished. Best model saved at: {checkpoint_callback.best_model_path}")
    
    return trainer

if __name__ == '__main__':
    args = load_args()
    config = load_yaml_param_settings(args.config)

    # -- modality (ppg|ecg) -> config -----------------------------------------
    config.setdefault('vitaldb_data', {})
    config['llm_config']['signal_type'] = args.modality        # branches prompt/taxonomy/CoT
    config['vitaldb_data']['channel'] = args.modality          # dataset npz channel
    config['vitaldb_data']['num_workers'] = args.num_workers   # DataLoader workers
    # per-run overrides (do not mutate the shared config); the LR schedule also reads max_steps.
    if args.batch_size is not None:
        config['trainer_params']['batch_size']['stage2'] = args.batch_size
    if args.max_steps is not None:
        config['trainer_params']['max_steps']['stage2'] = args.max_steps
    if args.modality == 'ecg':
        config['vitaldb_data']['jsonl_dir'] = 'outputs/ecg_jsonl/windows'
    else:
        config['vitaldb_data'].setdefault('jsonl_dir', 'outputs/llm_jsonl/windows')
    if args.encoder:
        config['pretrained_tsmodel_path'] = args.encoder       # CLI encoder-path override
    print(f"[*] modality={args.modality} | encoder={config['pretrained_tsmodel_path']} | "
          f"jsonl={config['vitaldb_data'].get('jsonl_dir')} | image_dir={config['vitaldb_data'].get('image_dir')} | "
          f"strategy={args.strategy}")

    datamodule = DataModule(config)
    datamodule.setup()

    # split_caseids/VitalDBArrhythmiaDataset call random.seed(42) for reproducible
    # splits, which leaves the global `random` module in a deterministic state.
    # wandb's artifact ID generator (generate_fast_id) also draws from this same
    # global state, so every run produced identical artifact client IDs and
    # collided (HTTP 409 on createArtifact) once one was registered server-side.
    # Re-seed from OS entropy here so wandb gets unique IDs again.
    random.seed(None)

    trainer = train_stage2(
        config=config,
        datamodule=datamodule,
        gpu_device_ind=args.gpu_device_ind,
        checkpoint_path=args.resume, 
    )

    print(f"Best model path: {trainer.checkpoint_callback.best_model_path}")
    print(f"Best model score: {trainer.checkpoint_callback.best_model_score}")
    
    wandb.finish()
