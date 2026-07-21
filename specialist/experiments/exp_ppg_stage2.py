import sys
import os
sys.path.insert(0, os.path.abspath('.'))
import textwrap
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
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Tuple, Optional, List

from src.models.specialist.specialist import SpecialistCombinedModel

class ExpStage2(pl.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        
        self.model = SpecialistCombinedModel(
                        self.config
                )

        
    def forward(self, batch_obj, attention_mask, batch_idx=None):

        questions = batch_obj.questions
        answers = batch_obj.answers

        loss, loss_dict = self.model(
                batch_obj,
                attention_masks=attention_mask,
                return_logits=False
            )

        if not self.training and batch_idx == 0:

            generated_answers = self.model.generate(
                            batch_obj,
                            attention_masks=attention_mask,
                        )

            b = np.random.randint(0, len(batch_obj.ori_timeseries))

            question_text = questions[b]
            true_answer_text = answers[b]
            gen_answer_text = generated_answers[b]

            x_true = batch_obj.ori_timeseries[b]
            if isinstance(x_true, torch.Tensor):
                x_true = x_true.cpu().numpy()
            else:
                x_true = np.array(x_true)

            fig, ax = plt.subplots(1, 1, figsize=(10, 4))
            ax.plot(x_true, label='Input PPG', color='blue', alpha=0.8)
            ax.set_title(f"PPG Signal (Epoch {self.current_epoch})")
            ax.legend()

            columns = ["Epoch", "Sample_Idx", "Question", "Ground_Truth", "Generated_Answer", "Signal_Plot"]
            data_table = wandb.Table(columns=columns)

            data_table.add_data(
                self.current_epoch,
                b,
                question_text,
                true_answer_text,
                gen_answer_text,
                wandb.Image(fig)
            )

            self.logger.experiment.log({
                "validation/qa_results_table": data_table
            }, step=self.global_step)

            plt.close(fig)

        return loss, loss_dict

    def training_step(self, batch, batch_idx):

        batch_obj = batch
        loss, loss_dict = self.forward(batch_obj, attention_mask=None, batch_idx=batch_idx)

        if not torch.isfinite(loss):
            # AdamW updates m/v from the gradient even when lr's warmup
            # multiplier is 0 (0 * nan == nan), so a single non-finite loss
            # would otherwise permanently turn every trainable parameter
            # into NaN on the very next optimizer step. Skip the update and
            # report which sample caused it so the underlying data issue can
            # be tracked down.
            print(f"[!] non-finite train loss ({loss.item()}) at global_step="
                  f"{self.global_step}, batch_idx={batch_idx}, "
                  f"orig_lens={batch_obj.orig_lens}, "
                  f"question[0]={batch_obj.questions[0][:120]!r}; skipping this batch.")
            return None

        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/llm_loss', loss_dict['llm_loss'], on_step=True, on_epoch=False)
        self.log('train/hint_local_norm', loss_dict['local_hint_norm'], on_step=True, on_epoch=False)
        self.log('train/hint_text_norm', loss_dict['text_token_norm'], on_step=True, on_epoch=False)

        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):

        batch_obj = batch
        loss, loss_dict = self.forward(batch_obj, attention_mask=None, batch_idx=batch_idx)

        self.log('val/loss', loss, prog_bar=True)
        self.log('val/llm_loss', loss_dict['llm_loss'])
        self.log('val/hint_local_norm', loss_dict['local_hint_norm'])
        self.log('val/hint_text_norm', loss_dict['text_token_norm'])

        return loss

    def configure_optimizers(self):
        import math
        opt = torch.optim.AdamW(self.parameters(), lr=self.config['exp_params']['lr']['stage2'])
        # step-based schedule: linear warmup -> cosine annealing -> 0 (not epoch-based).
        max_steps = int(self.config['trainer_params']['max_steps']['stage2'])
        warmup    = int(max_steps * self.config['exp_params']['linear_warmup_rate'])

        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / max(1, warmup)                       # linear warmup
            progress = (step - warmup) / max(1, max_steps - warmup)      # 0..1
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))  # cosine -> 0

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {'optimizer': opt,
                'lr_scheduler': {'scheduler': sched, 'interval': 'step', 'frequency': 1}}