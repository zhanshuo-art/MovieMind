"""IG-XRec：LightGCN 交互图编码 + XSimGCL 表示扰动对比 + 类型兴趣辅助分支。

改进点（本课程项目设计，非原论文模块）：
1. 类型兴趣辅助分支：类型多热 -> 投影 -> 与协同用户表示对齐（L_intent）。
2. 训练时由 train.py 叠加 L_BPR + λ_cl·L_cl + λ_intent·L_intent + λ2·||Θ||²。
打分时只用协同表示（与 LightGCN / XSimGCL 公平对比）；内容分支仅参与训练对齐，
并在冷启动场景作为独立内容打分器（RecommendationService 使用）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .intent_branch import IntentBranch
from .propagate import perturb, propagate


class IGXRec(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 2,
        norm_adj: torch.Tensor | None = None,
        genre_mat: torch.Tensor | None = None,
        genre_hidden: int = 64,
        **kwargs,
    ):
        super().__init__()
        if norm_adj is None or genre_mat is None:
            raise ValueError("IGXRec 需要 norm_adj 与 genre_mat")
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.register_buffer("norm_adj", norm_adj, persistent=False)
        self.ego_emb = nn.Embedding(n_users + n_items, embedding_dim)
        nn.init.normal_(self.ego_emb.weight, std=0.1)
        self.intent = IntentBranch(
            n_items=n_items,
            n_genres=genre_mat.shape[1],
            embedding_dim=embedding_dim,
            genre_hidden=genre_hidden,
            genre_mat=genre_mat,
        )

    @staticmethod
    def _perturb(x: torch.Tensor, eps: float) -> torch.Tensor:
        """均匀噪声扰动，噪声模长固定为 eps（见 propagate.perturb）。"""
        return perturb(x, eps)

    def _propagate_from(self, emb: torch.Tensor) -> torch.Tensor:
        return propagate(self.norm_adj, emb, self.n_layers)

    def forward_with_views(self, eps: float = 0.1):
        base = self.ego_emb.weight
        main = self._propagate_from(base)
        pert = self._propagate_from(self._perturb(base, eps))
        return (main[: self.n_users], main[self.n_users :]), (
            pert[: self.n_users],
            pert[self.n_users :],
        )

    def forward(self):
        embs = self._propagate_from(self.ego_emb.weight)
        return embs[: self.n_users], embs[self.n_users :]

    def score(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        ue, ie = self.forward()
        return (ue[users] * ie[items]).sum(dim=-1)

    def intent_views(self, users: torch.Tensor, user_genre_pref: torch.Tensor):
        """返回 (协同用户表示, 辅助兴趣表示)，用于对齐损失。"""
        ue, _ = self.forward()
        return ue[users], self.intent(user_genre_pref[users])
