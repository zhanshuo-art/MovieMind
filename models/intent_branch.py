"""意图（类型兴趣）辅助分支。

思路：由电影类型多热向量聚合成用户类型偏好，再投影到与协同表示同维，用于对齐损失。
这是受 IHGCL "多视图 / 意图辅助表示" 启发的简化工程改造，不是原论文算法复现。

约定：用户类型偏好由调用方用**训练集**交互预先聚合为稠密矩阵
(n_users, n_genres)（见 training/train.py 的 build_user_genre_profile），
本模块只负责投影与内容向量，不做采样或数据访问。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class IntentBranch(nn.Module):
    def __init__(self, n_items: int, n_genres: int, embedding_dim: int = 64,
                 genre_hidden: int = 64, genre_mat: torch.Tensor | None = None):
        super().__init__()
        if genre_mat is None:
            raise ValueError("IntentBranch 需要 genre_mat")
        self.n_items = n_items
        self.n_genres = n_genres
        self.embedding_dim = embedding_dim
        self.register_buffer("genre_mat", genre_mat.float(), persistent=False)
        # 物品侧：类型 -> d（物品内容向量，供冷启动内容打分）
        self.item_proj = nn.Sequential(
            nn.Linear(n_genres, genre_hidden),
            nn.ReLU(),
            nn.Linear(genre_hidden, embedding_dim),
        )
        # 用户侧：类型偏好 -> d（与协同用户表示对齐）
        self.user_proj = nn.Sequential(
            nn.Linear(n_genres, genre_hidden),
            nn.ReLU(),
            nn.Linear(genre_hidden, embedding_dim),
        )

    def forward(self, user_genre_pref: torch.Tensor) -> torch.Tensor:
        """user_genre_pref: (B, n_genres) -> (B, d) 辅助兴趣表示。"""
        return self.user_proj(user_genre_pref)

    def item_content_emb(self) -> torch.Tensor:
        """(n_items, d) 物品内容表示。"""
        return self.item_proj(self.genre_mat)
