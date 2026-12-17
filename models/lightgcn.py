"""LightGCN：仅用对称归一化邻接做多层邻居传播，层表示均值聚合。"""
from __future__ import annotations

import torch
import torch.nn as nn

from .propagate import propagate


class LightGCN(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 2,
        norm_adj: torch.Tensor | None = None,
        **kwargs,
    ):
        super().__init__()
        if norm_adj is None:
            raise ValueError("LightGCN 需要 norm_adj（稀疏或稠密张量）")
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.register_buffer("norm_adj", norm_adj, persistent=False)
        self.ego_emb = nn.Embedding(n_users + n_items, embedding_dim)
        nn.init.normal_(self.ego_emb.weight, std=0.1)

    def forward(self):
        final = propagate(self.norm_adj, self.ego_emb.weight, self.n_layers)
        return final[: self.n_users], final[self.n_users :]

    def score(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        ue, ie = self.forward()
        return (ue[users] * ie[items]).sum(dim=-1)
