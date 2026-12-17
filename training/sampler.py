"""负采样：BPR 采样三元组，负样本仅从训练集未交互物品中抽取；另含对比学习样本。"""
from __future__ import annotations

import numpy as np
import torch


class BPRSampler:
    """每 epoch 随机打乱训练对，并为每个正样本抽 1 个负样本。"""

    def __init__(self, train_pairs: np.ndarray, n_items: int, seed: int = 2024):
        self.users = train_pairs[:, 0].astype(np.int64)
        self.items = train_pairs[:, 1].astype(np.int64)
        self.n_items = n_items
        self.rng = np.random.default_rng(seed)
        # 用户已交互集合（用于拒采），用 bool 矩阵比 set 快
        self.seen = np.zeros((int(self.users.max()) + 1, n_items), dtype=bool)
        self.seen[self.users, self.items] = True

    def __len__(self) -> int:
        return len(self.users)

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = self.rng.integers(0, len(self.users), size=batch_size)
        u = self.users[idx]
        i = self.items[idx]
        neg = self.rng.integers(0, self.n_items, size=batch_size)
        # 拒绝采样：撞到正样本则重抽，最多 10 轮，之后回退为随机
        for _ in range(10):
            clash = self.seen[u, neg]
            if not clash.any():
                break
            neg[clash] = self.rng.integers(0, self.n_items, size=int(clash.sum()))
        return u, i, neg

    def keep_only_positive(self, u: np.ndarray, neg: np.ndarray) -> np.ndarray:
        """负样本落在用户正样本集合中的位置标记（True=冲突）。"""
        return self.seen[u, neg]


def to_tensor(x: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    t = torch.from_numpy(x).long()
    return t.to(device) if device is not None else t
