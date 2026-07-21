import torch
import torch.nn as nn
import torch.nn.functional as F

class PPGWeightedMSELoss(nn.Module):
    def __init__(self, patch_size, peak_weight=5.0, window_size=10, dist=25):
        super().__init__()
        self.patch_size = patch_size
        self.peak_weight = peak_weight 
        self.window_size = window_size
        self.dist = dist

    def find_peaks(self, sig, dist):
        thr = torch.mean(sig)
        mask = (sig > thr)
        is_max = torch.zeros_like(sig, dtype=torch.bool)
        is_max[1:-1] = (sig[1:-1] > sig[:-2]) & (sig[1:-1] > sig[2:]) & mask[1:-1]
        peak_idx = is_max.nonzero(as_tuple=True)[0]
        if len(peak_idx) > 1:
            keep = [True] * len(peak_idx)
            last_kept_idx = 0
            for i in range(1, len(peak_idx)):
                if peak_idx[i] - peak_idx[last_kept_idx] < dist:
                    keep[i] = False
                else: last_kept_idx = i
            peak_idx = peak_idx[torch.tensor(keep, device=sig.device)]
        return peak_idx

    def forward(self, pred, target_list, mask_indices, orig_lens):
        """
        pred: (B, 1, 500)
        target_list: List of Tensors
        mask_indices: (B, num_patches) -> 1: masked, 0: visible
        orig_lens: List of original lengths
        """
        B = pred.shape[0]
        total_loss = 0.0

        for i in range(B):
            curr_target = torch.as_tensor(target_list[i], device=pred.device).float()
            if curr_target.dim() == 1: curr_target = curr_target.unsqueeze(0)
            curr_orig_len = orig_lens[i]
            
            curr_pred = F.interpolate(pred[i].unsqueeze(0), size=curr_orig_len, mode='linear').squeeze(0)

            curr_mask_seq = mask_indices[i].unsqueeze(-1).repeat(1, self.patch_size).view(-1)
            curr_mask = F.interpolate(curr_mask_seq.float().view(1, 1, -1), size=curr_orig_len, mode='nearest').squeeze().bool()

            weights = torch.ones(curr_orig_len, device=pred.device)
            peaks = self.find_peaks(curr_target.squeeze(0), dist=self.dist)
            for p in peaks:
                weights[max(0, p-self.window_size):min(curr_orig_len, p+self.window_size)] = self.peak_weight

            if curr_mask.any():
                diff = (curr_pred.squeeze()[curr_mask] - curr_target.squeeze()[curr_mask]) ** 2
                weighted_diff = diff * weights[curr_mask]
                total_loss += weighted_diff.mean()
            else:
                pass  # no masked positions -> this sample contributes no loss

        return total_loss / B


class Stage1Loss(nn.Module):
    def __init__(self, d_proj: int, loss_config: dict):
        super(Stage1Loss, self).__init__()
        self.d_proj = d_proj
        self.recon_w = loss_config['reconstruction_loss_weight']
        self.anom_detect_w = loss_config['anomaly_detection_loss_weight']

    def masked_reconstruction_loss(self, reconstructed, original_time_series, mask_indices, attention_mask):

        batch_size, seq_len, num_features, _ = reconstructed.shape
        reconstructed = reconstructed.view(batch_size, seq_len, num_features)

        recon_target_mask = mask_indices.bool() & (~attention_mask.bool())
        mask_expanded = recon_target_mask.unsqueeze(-1).expand(-1, -1, num_features)

        if mask_expanded.sum() > 0:
            recon_loss = F.mse_loss(
                reconstructed[mask_expanded], 
                original_time_series[mask_expanded]
            )
        else:
            recon_loss = torch.tensor(0.0, device=reconstructed.device)
            
        return recon_loss

    def anomaly_detection_loss(self, logits, labels, attention_mask):
            """
            exclude attention mask and calculate loss & accuracy
            """

            if logits.dim() == 4:
                logits = torch.mean(logits, dim=-2) 
            
            logits = logits.view(-1, 2)   # (B * seq_len, 2)
            labels = labels.view(-1)      # (B * seq_len)

            valid_data_mask = ~attention_mask.view(-1).bool()
            
            if valid_data_mask.sum() > 0:

                v_logits = logits[valid_data_mask]
                v_labels = labels[valid_data_mask].long()

                anomaly_loss = F.cross_entropy(v_logits, v_labels)

                preds = torch.argmax(v_logits, dim=-1) 
                correct = (preds == v_labels).sum().item()
                total = v_labels.size(0)
                anomaly_acc = correct / total
                
            else:
                anomaly_loss = torch.tensor(0.0, device=logits.device)
                anomaly_acc = 0.0 
                
            return anomaly_loss, anomaly_acc

    def forward(self, reconstructed, original_time_series, mask_indices, logits, labels, attention_mask):
        """
        exclude attention mask
        """
        recon_loss = self.masked_reconstruction_loss(reconstructed, original_time_series, mask_indices, attention_mask)
        anom_loss, acc = self.anomaly_detection_loss(logits, labels, attention_mask)
              
        total_loss = self.recon_w * recon_loss + self.anom_detect_w * anom_loss
        
        loss_dict = {
            "total_loss": total_loss.item(),
            "recon_loss": recon_loss.item(),
            "anom_loss": anom_loss.item(),
            "detection_acc": acc
        }
        
        return total_loss, loss_dict



class AnomalyDetectionLoss(nn.Module):
    def __init__(self):
        super().__init__()



    def forward(self, pred, label, orig_lens):
        """
        pred: (B, 1, 500)
        target_list: List of Tensors
        mask_indices: (B, num_patches) -> 1: masked, 0: visible
        orig_lens: List of original lengths
        """
        B = pred.shape[0]
        total_loss = 0.0
        total_acc = 0.0

        for i in range(B):
            curr_target = torch.as_tensor(label[i], device=pred.device).float()
            if curr_target.dim() == 1: curr_target = curr_target.unsqueeze(0)
            curr_orig_len = orig_lens[i]

            curr_pred = F.interpolate(pred[i].unsqueeze(0), size=curr_orig_len, mode='linear').squeeze(0)
            total_loss += F.binary_cross_entropy_with_logits(curr_pred, curr_target)
            
            preds = (curr_pred > 0).float()

            correct = (preds == curr_target).sum().item()
            total = curr_target.size(1)
            anomaly_acc = correct / total 
            total_acc += anomaly_acc

        return total_loss / B, total_acc / B

