"""损失函数：BPR、InfoNCE 对比损失、意图对齐损失。"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bpr_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor) -> torch.Tensor:
    pos_scores = (user_emb * pos_emb).sum(dim=-1)
    neg_scores = (user_emb * neg_emb).sum(dim=-1)
    return -F.logsigmoid(pos_scores - neg_scores).mean()


def infonce_loss(view_a: torch.Tensor, view_b: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """对称 InfoNCE：batch 内同一样本的两个视图互为正样本。"""
    a = F.normalize(view_a, dim=-1)
    b = F.normalize(view_b, dim=-1)
    logits = (a @ b.t()) / temperature
    labels = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def intent_alignment_loss(collab: torch.Tensor, intent: torch.Tensor) -> torch.Tensor:
    """协同用户表示与类型兴趣表示的对齐（余弦相似度回归到 1）。

    用 1 - cos 而非 MSE，因为辅助表示方向比模长更有意义。
    """
    sim = F.cosine_similarity(collab, intent, dim=-1)
    return (1.0 - sim).mean()


def l2_reg(*params: torch.Tensor) -> torch.Tensor:
    reg = torch.zeros((), device=params[0].device)
    for p in params:
        reg = reg + p.pow(2).sum()
    return reg
