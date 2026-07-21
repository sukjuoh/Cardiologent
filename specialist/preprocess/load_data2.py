from torch.utils.data import DataLoader
from .preprocessing2 import PretrainBatch, PPGDataset 
import torch

def collate_fn(batch_list: list) -> PretrainBatch:

    x = torch.stack([torch.as_tensor(item['x']) for item in batch_list])
    ori_timeseries = [torch.tensor(item['ori_timeseries']) for item in batch_list]
    labels = [torch.tensor(item['anomaly_label']) for item in batch_list]
    orig_lens = [item['orig_len'] for item in batch_list]
    r_peaks = [item.get('r_peaks') for item in batch_list]  # None if label not available

    has_qa = 'questions' in batch_list[0]
    start_indices = [item.get('start_indices') for item in batch_list] if has_qa else None
    end_indices = [item.get('end_indices') for item in batch_list] if has_qa else None
    questions = [item.get('questions') for item in batch_list] if has_qa else None
    answers = [item.get('answers') for item in batch_list] if has_qa else None

    batch_obj = PretrainBatch(
        x=x,
        ori_timeseries=ori_timeseries,
        labels=labels,
        orig_lens=orig_lens,
        start_indices=start_indices,
        end_indices=end_indices,
        questions=questions,
        answers=answers,
        r_peaks=r_peaks,
    )
    return batch_obj

def build_data_pipeline(config, batch_size, kind, get_qa:bool=False):

    dataset = PPGDataset(
        kind=kind, 
        config=config,
        get_qa=get_qa
    )
    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=config.get('num_workers', 0),
        collate_fn=collate_fn,
        pin_memory=True
    )