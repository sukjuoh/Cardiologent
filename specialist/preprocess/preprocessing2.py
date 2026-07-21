import torch
from typing import List, Optional, Any
from torch.utils.data import Dataset
import numpy as np
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from dataclasses import dataclass
import json


@dataclass
class PretrainBatch:
    x: torch.Tensor                # (B, 1, target_len)
    ori_timeseries: List[torch.Tensor]
    labels: List[torch.Tensor]
    orig_lens: List[int]
    questions: Optional[List[str]] = None
    answers: Optional[List[str]] = None
    start_indices: Optional[List[int]] = None
    end_indices: Optional[List[int]] = None
    r_peaks: Optional[List[List[int]]] = None  # labeled R-peak indices per sample


class PPGDataset(Dataset):
    def __init__(self, kind, config: dict, get_qa: bool = False):
        assert kind in ['train', 'valid', 'test']
        self.kind = kind
        self.config = config
        self.dataset_cfg = self.config['ppg_data']
        self.get_qa = get_qa
        self.target_len = self.dataset_cfg['target_length']

        self.base_path = Path(self.dataset_cfg['data_path'])
        self.data_path = self.base_path / self.kind

        self.sample_files = sorted([f for f in os.listdir(self.data_path) if f.startswith('ppg_series')])

        rpeak_dir = self.dataset_cfg.get('rpeak_label_dir', None)
        self.rpeak_label_dir = Path(rpeak_dir) if rpeak_dir else None

    @staticmethod
    def scale(x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 1:
            x = x.unsqueeze(0) # (1, L_orig)

        x_min = x.min(dim=-1, keepdim=True).values
        x_max = x.max(dim=-1, keepdim=True).values
        denom = torch.clamp(x_max - x_min, min=1e-4)
        x = (x - x_min) / denom
        return x

    def __len__(self):
        return len(self.sample_files)

    def __getitem__(self, idx):
        ts_filename = self.sample_files[idx]
        target_file = self.data_path / ts_filename

        with open(target_file, 'r') as f:
            data = json.load(f)
        
        x_raw = np.array(data['original_data']['time_series']).astype(np.float32)
        y_raw = np.array(data['original_data']['arrhythmia_mask']).astype(np.float32)

        curr_len = x_raw.shape[0]

        x_scaled_original = self.scale(x_raw) # (1, curr_len)
        
        x_interpolated = F.interpolate(
            x_scaled_original.unsqueeze(0), 
            size=self.target_len, 
            mode='linear', 
            align_corners=False
        ).squeeze(0)

        # Load R-peak labels if available
        r_peaks = None
        if self.rpeak_label_dir is not None:
            stem = Path(ts_filename).stem
            label_file = self.rpeak_label_dir / f"{stem}_peaks.json"
            if label_file.exists():
                with open(label_file) as f:
                    r_peaks = json.load(f)['peaks']

        res = {
            'x': x_interpolated,
            'ori_timeseries': x_scaled_original.squeeze(0).tolist(),
            'anomaly_label': y_raw.tolist(),
            'orig_len': curr_len,
            'r_peaks': r_peaks,
        }

        if self.get_qa:
            windows_data = data.get('windows', [])            
            qa_pair = windows_data[0]
            window_range = qa_pair.get('window_range', {})
            
            res.update({
                'start_indices': window_range.get('start', 0),
                'end_indices': window_range.get('end', curr_len),
                'questions': qa_pair.get('question', ""),
                'answers': qa_pair.get('answer', "")
            })
        
        return res