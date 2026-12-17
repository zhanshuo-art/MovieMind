"""流行度感知重排序：s' = s - alpha * log(1 + pop_train(i))。

保留原始名次，便于 UI 与评测同时展示重排前后对比。
"""
from __future__ import annotations

import numpy as np


CANDIDATE_LIMIT = 100


def popularity_penalty(popularity: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * np.log1p(np.asarray(popularity, dtype=np.float32))


def rerank_scores(
    item_idx: np.ndarray,
    scores: np.ndarray,
    popularity: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """对候选子集返回重排后的分数（与 item_idx 对齐）。"""
    if alpha == 0.0:
        return scores.copy()
    return scores - popularity_penalty(popularity[item_idx], alpha)


def select_and_rerank(
    item_idx: np.ndarray,
    scores: np.ndarray,
    popularity: np.ndarray,
    alpha: float,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return item positions, original ranks, and revised scores per row."""
    candidates = np.argsort(-scores, axis=-1, kind="stable")[..., :CANDIDATE_LIMIT]
    candidate_scores = np.take_along_axis(scores, candidates, axis=-1)
    revised = rerank_scores(item_idx[candidates], candidate_scores, popularity, alpha)
    order = np.argsort(-revised, axis=-1, kind="stable")[..., :top_k]
    return (
        np.take_along_axis(candidates, order, axis=-1),
        order + 1,
        np.take_along_axis(revised, order, axis=-1),
    )


def rerank_with_ranks(
    item_idx: np.ndarray,
    scores: np.ndarray,
    popularity: np.ndarray,
    alpha: float,
    top_k: int,
) -> list[dict]:
    """在候选上重排并返回含 rank_before / rank_after 的列表。

    参数
    ----
    item_idx : 候选物品（建议已按原始分数降序）
    scores   : 与 item_idx 对齐的原始分数
    """
    item_idx = np.asarray(item_idx)
    scores = np.asarray(scores, dtype=np.float32)
    if alpha:
        positions, original_ranks, revised = select_and_rerank(
            item_idx, scores, popularity, alpha, top_k,
        )
    else:
        positions = np.argsort(-scores)[:top_k]
        original_ranks = np.arange(1, len(positions) + 1)
        revised = scores[positions]

    out = []
    for new_rank, pos in enumerate(positions, start=1):
        out.append({
            "item_idx": int(item_idx[pos]),
            "score": float(scores[pos]),
            "rerank_score": float(revised[new_rank - 1]),
            "rank_before": int(original_ranks[new_rank - 1]),
            "rank_after": int(new_rank),
        })
    return out
