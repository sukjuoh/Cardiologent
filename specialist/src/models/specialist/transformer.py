import torch
from torch import nn, Tensor
import torch.nn.functional as F
from typing import Type
from einops import rearrange
from .layer_norm import RMSNorm

"""
ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/transformer.pys
"""

class Attention(nn.Module):
    def __init__(self, embedding_dim, num_heads, self_attn=True, dropout=0.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.self_attn = self_attn

        assert embedding_dim % num_heads == 0
        self.head_dim = embedding_dim // num_heads

        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        # x: (B, L, C)
        b, l, c = x.shape
        x = x.reshape(b, l, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)   # (B, H, L, D)

    def merge_heads(self, x):
        # x: (B, H, L, D)
        b, h, l, d = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, l, h * d)
        return x

    def forward(self, q: Tensor, k: Tensor = None, v: Tensor = None):
        if self.self_attn:
            k = v = q

        # projections
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        # split heads -> (B, H, L, D)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)


        # scaled dot product attention
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )

        # combine heads
        out = self.merge_heads(out)

        out = self.out_proj(out)     # (B,L,C)
        out = self.dropout(out)
        return out


def elu_feature_map(x):
    return torch.nn.functional.elu(x) + 1


class LinearAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, eps=1e-6):
        super().__init__()       
        self.q = nn.Linear(embedding_dim, embedding_dim)
        self.k = nn.Linear(embedding_dim, embedding_dim)
        self.v = nn.Linear(embedding_dim, embedding_dim)

        self.nheads = num_heads
        self.feature_map = elu_feature_map
        self.eps = eps

    def forward(self, query, key=None, value=None):
        """ Multi-Head linear attention proposed in "Transformers are RNNs"
        """
        if key == None: 
            key = query
        
        if value == None:
            value = query

        q = rearrange(self.q(query), 'B L (H D) -> B L H D', H=self.nheads)
        k = rearrange(self.k(key), 'B L (H D) -> B L H D', H=self.nheads)
        v = rearrange(self.v(value), 'B L (H D) -> B L H D', H=self.nheads)


        Q = self.feature_map(q)
        K = self.feature_map(k)

        v_length = v.size(1)
        v = v / v_length  # prevent fp16 overflow
        KV = torch.einsum("nshd,nshv->nhdv", K, v)  # (S,D)' @ S,V
        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)
        queried_values = torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length
        queried_values = rearrange(queried_values, "B L H D -> B L (H D)")

        return queried_values.contiguous()



class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim:int, num_heads:int, self_attn=True, dropout=0.0):
        super().__init__()

        self.self_attn = Attention(embedding_dim, num_heads, self_attn)
        self.drop = nn.Dropout(dropout)


    def forward(self, q, k=None ,v=None):
        attn = self.self_attn(q=q, k=k, v=v)
        attn = q + self.drop(attn)

        return attn

        
class LinearTransformerBlock(nn.Module):
    def __init__(self, embedding_dim:int, num_heads:int, dropout=0.0):
        super().__init__()

        self.self_attn = LinearAttention(embedding_dim, num_heads)
        self.drop = nn.Dropout(dropout)


    def forward(self, x):
        attn = self.self_attn(query=x)
        attn = x + self.drop(attn)

        return attn



class SimpleEncoder(nn.Module):
    def __init__(self, depth: int, embedding_dim: int, num_heads: int, expension: int, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(embedding_dim, embedding_dim*expension)
        self.layers = nn.ModuleList([
            TransformerBlock(embedding_dim*expension, num_heads, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = RMSNorm(embedding_dim*expension, eps=1e-5)
        self.linear2 = nn.Linear(embedding_dim*expension, embedding_dim)
    
    def forward(self, x):
        x = self.linear1(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x) 
        return self.linear2(x)



class SimpleDecoder(nn.Module):
    def __init__(self, depth: int, decoder_dim: int, num_heads: int, num_tokens: int, output_dim: int, dropout=0.0):
        super().__init__()

        self.num_tokens = num_tokens
        self.decoder_embed = nn.Linear(output_dim, decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos_embed = nn.Embedding(self.num_tokens + 1, decoder_dim)
        
        self.layers = nn.ModuleList([
            TransformerBlock(decoder_dim, num_heads, dropout=dropout)
            for _ in range(depth)
        ])
        
        self.norm = RMSNorm(decoder_dim, eps=1e-5)
        
        self.head = nn.Linear(decoder_dim, output_dim)

    def forward(self, x, ids_restore):

        x = self.decoder_embed(x)
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
        
        x_all = torch.cat([x, mask_tokens], dim=1) # (B, L_total, D_dec)
        x_all = torch.gather(x_all, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))

        b, n, c = x_all.shape
        position_embeddings = self.decoder_pos_embed.weight[:n, :]

        x_all = x_all + position_embeddings

        for layer in self.layers:
            x_all = layer(x_all)

        x_all = self.norm(x_all)     
        x_out = self.head(x_all)
        
        return x_out

