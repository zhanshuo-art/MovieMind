"""早停：以验证集 NDCG@20 为准，patience 内无提升则停止，保留最优权重。"""
from __future__ import annotations

import copy


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = float("-inf") if mode == "max" else float("inf")
        self.best_epoch = -1
        self.best_state: dict | None = None
        self.bad_epochs = 0

    def _improved(self, score: float) -> bool:
        if self.mode == "max":
            return score > self.best_score + self.min_delta
        return score < self.best_score - self.min_delta

    def step(self, score: float, model, epoch: int) -> bool:
        """返回 True 表示应当停止训练。"""
        if self._improved(score):
            self.best_score = score
            self.best_epoch = epoch
            self.bad_epochs = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience
