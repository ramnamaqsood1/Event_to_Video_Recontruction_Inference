import math

import torch
from torch import nn


class PositionEmbeddingSine(nn.Module):
    """Sine positional encoding for token sequences [B, N, C]."""

    def __init__(self, num_pos_feats=256, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi if scale is None else scale

    def forward(self, x):
        b, n, _ = x.shape
        y_embed = torch.arange(n, dtype=torch.float32, device=x.device).unsqueeze(0).repeat(b, 1)
        if self.normalize:
            y_embed = y_embed / (y_embed[:, -1:] + 1e-6) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos = y_embed[:, :, None] / dim_t
        pos = torch.stack((pos[:, :, 0::2].sin(), pos[:, :, 1::2].cos()), dim=3).flatten(2)
        return pos


def build_position_encoding(position_embedding, hidden_dim):
    if position_embedding in ('v2', 'sine', None):
        return PositionEmbeddingSine(hidden_dim, normalize=True)
    raise ValueError(f"Unsupported position embedding: {position_embedding}")
