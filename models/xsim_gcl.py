"""XSimGCL：在表示空间叠加均匀噪声构造对比视图（无需图增强）。

参考：Yu et al., XSimGCL, TKDE 2023.
- 每次前向：对 ego embedding 加 eps 级噪声，再传播得到视图 1 表示；视图 2 只用原表示。
- 对比损失用 InfoNCE（温度 tau），用户侧与物品侧分别计算，按 batch 内同一样本为正样本。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .propagate import perturb, propagate


class XSimGCL(nn.Module):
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
            raise ValueError("XSimGCL 需要 norm_adj")
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.register_buffer("norm_adj", norm_adj, persistent=False)
        self.ego_emb = nn.Embedding(n_users + n_items, embedding_dim)
        nn.init.normal_(self.ego_emb.weight, std=0.1)

    @staticmethod
    def _perturb(x: torch.Tensor, eps: float) -> torch.Tensor:
        """均匀噪声扰动，噪声模长固定为 eps（见 propagate.perturb）。"""
        return perturb(x, eps)

    def forward_with_views(self, eps: float = 0.1):
        """返回 (主视图 (u,i), 扰动视图 (u,i))。"""
        base = self.ego_emb.weight
        main = propagate(self.norm_adj, base, self.n_layers)
        pert = propagate(self.norm_adj, self._perturb(base, eps), self.n_layers)
        return (main[: self.n_users], main[self.n_users :]), (
            pert[: self.n_users],
            pert[self.n_users :],
        )

    def forward(self):
        embs = propagate(self.norm_adj, self.ego_emb.weight, self.n_layers)
        return embs[: self.n_users], embs[self.n_users :]

    def score(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        ue, ie = self.forward()
        return (ue[users] * ie[items]).sum(dim=-1)
