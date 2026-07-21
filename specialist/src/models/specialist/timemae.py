import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from jaxtyping import Float, Int
from einops import rearrange
from .transformer import SimpleEncoder, SimpleDecoder


def random_masking(x, mask_ratio):
    """
    x: Batch, Length, Dimension
    """
    B, L, D = x.shape
    len_keep = int(L * (1 - mask_ratio))

    noise = torch.rand(B, L, device=x.device) # [B, L]
    ids_shuffle = torch.argsort(noise, dim=1)  # [B, L]

    ids_restore = torch.argsort(ids_shuffle, dim=1) # [B, L]

    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

    mask = torch.ones([B, L], device=x.device)
    mask[:, :len_keep] = 0

    mask = torch.gather(mask, dim=1, index=ids_restore)

    return x_masked, mask, ids_restore


class Reconstruction(nn.Module):

    def __init__(self, d_model, d_proj, patch_size, num_patches, num_features):
        super().__init__()

        self.d_model = d_model
        self.d_proj = d_proj
        self.patch_size = patch_size
        self.num_features = num_features
        self.num_patches = num_patches
        self.projection_layer = nn.Linear(d_model, patch_size * d_proj)

    def forward(self, embeddings):
        B, L, C = embeddings.shape
        patch_embeddings = embeddings  # (B, L, d_model)
        patch_proj = self.projection_layer(patch_embeddings)  # (B, L, patch_size * d_proj)
        local_embeddings = patch_proj.view(B, self.num_features, self.num_patches, self.patch_size, self.d_proj)
        local_embeddings = local_embeddings.permute(0, 2, 3, 1, 4)  # (B, num_patches, patch_size, num_features, d_proj)
        local_embeddings = local_embeddings.view(B, -1, self.num_features, self.d_proj) # (B, seq_len, num_features, d_proj)

        return local_embeddings       




class TimeMAE(nn.Module):
    """
    Time Series Encoder with PatchTST-like patching, RoPE.

    Args:
        d_model (int): Model dimension
        d_proj (int): Projection dimension
        patch_size (int): Size of each patch
        num_layers (int): Number of encoder layers
        num_heads (int): Number of attention heads
        d_ff_dropout (float): Dropout rate
        max_total_tokens (int): Maximum sequence length
        use_rope (bool): Use RoPE if True
        num_features (int): Number of features in the time series
        activation (str): "relu" or "gelu"

    Inputs:
        time_series (Tensor): Shape (batch_size, seq_len, num_features)
        mask (Tensor): Shape (batch_size, seq_len)

    Outputs:
        local_embeddings (Tensor): Shape (batch_size, seq_len, num_features, d_proj)
    """
    def __init__(self, d_model=2048, d_proj=512, patch_size=32, num_layers=6, num_heads=8,
                 d_ff_dropout=0.1, num_features=1, exp_ratio=4, target_length=500, mask_ratio=0.75, activation="relu"):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.d_proj = d_proj
        self.depth = num_layers
        self.num_heads = num_heads
        self.d_ff_dropout = d_ff_dropout
        self.num_features = num_features
        self.activation = activation
        self.exp_ratio = exp_ratio
        self.mask_ratio = mask_ratio
        self.target_length = target_length
        self.num_patches = target_length//patch_size

        self.pos_embed = nn.Embedding(self.target_length // self.patch_size, d_model)

        self.embedding_layer = nn.Linear(patch_size, d_model)

        self.encoder = SimpleEncoder(depth=self.depth, embedding_dim=d_model, num_heads=self.num_heads, expension=self.exp_ratio, dropout=self.d_ff_dropout)
        self.decoder = SimpleDecoder(depth=self.depth//2, decoder_dim=d_model//2, num_heads=self.num_heads//2, num_tokens=self.num_patches, output_dim=d_model, dropout=self.d_ff_dropout)

        # Output projection layers
        self.projection_layer = Reconstruction(self.d_model, self.d_proj, self.patch_size, self.num_patches, self.num_features)
        self._init_parameters()

    def _init_parameters(self):
        for name, param in self.named_parameters():
            if 'weight' in name and 'linear' in name:
                if self.activation in ["relu", "gelu"]:
                    nn.init.kaiming_uniform_(param, nonlinearity='relu')
                else:
                    nn.init.kaiming_uniform_(param, nonlinearity='leaky_relu')
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)


    def encode(self, time_series):

        B, num_features, seq_len = time_series.size()
        num_patches = seq_len // self.patch_size
        patches = rearrange(time_series, 'b n (p s) -> b p s n', n=num_features, p=num_patches, s=self.patch_size)
        patches = patches.permute(0, 3, 1, 2).contiguous()
        patches = patches.view(B, num_features * num_patches, self.patch_size)
        embedded_patches = self.embedding_layer(patches)
        L = embedded_patches.shape[1]
        embedded_patches = embedded_patches + self.pos_embed.weight[:L, :]
        encoded = self.encoder(embedded_patches)          # encode all patches, no masking
        return encoded                                    # (B, num_patches, d_model)

    def forward(self, time_series):

        B, num_features, seq_len = time_series.size()

        # Convert to patches
        num_patches = seq_len // self.patch_size
        patches = rearrange(time_series, 'b n (p s) -> b p s n', n=num_features, p=num_patches, s=self.patch_size)
        #patches = time_series.view(B, num_patches, self.patch_size, num_features)
        patches = patches.permute(0, 3, 1, 2).contiguous()  # (B, num_features, num_patches, patch_size)
        patches = patches.view(B, num_features * num_patches, self.patch_size)  # (B, L, patch_size)

        # Embed patches
        embedded_patches = self.embedding_layer(patches)  # (B, L, d_model)
        

        _, L, _ = embedded_patches.shape
        position_embeddings = self.pos_embed.weight[:L, :]
        embedded_patches = embedded_patches + position_embeddings

        x_masked, mask, ids_restore = random_masking(embedded_patches, self.mask_ratio)

        masked_embed = self.encoder(x_masked)
        recon_embed = self.decoder(masked_embed, ids_restore)

        local_embeddings = self.projection_layer(recon_embed)


        return local_embeddings, mask
