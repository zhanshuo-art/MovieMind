"""BPR-MF 基线：用户/物品潜向量 + BPR 成对排序损失。"""
from __future__ import annotations

import torch
import torch.nn as nn


class BPRMF(nn.Module):
    def __init__(self, n_users: int, n_items: int, embedding_dim: int = 64, **kwargs):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.user_emb = nn.Embedding(n_users, embedding_dim)
        self.item_emb = nn.Embedding(n_items, embedding_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def forward(self):
        return self.user_emb.weight, self.item_emb.weight

    def score(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        ue, ie = self.forward()
        return (ue[users] * ie[items]).sum(dim=-1)
