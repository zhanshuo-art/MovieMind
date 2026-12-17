"""统一评估：全排序 Recall / NDCG / Precision@K + Coverage / AvgPopularity / TailCoverage。

所有模型必须通过本模块的 evaluate_model 评估，使用同一测试集与同一排除规则。
"""
from __future__ import annotations

import numpy as np

from recommender.reranker import CANDIDATE_LIMIT, select_and_rerank

_DEFAULT_TOPK = (10, 20)


def _dcg(hit_ranks: list[int], k: int) -> float:
    """单个用户的 DCG（只有 1 个正样本时 rank 从 1 开始）。"""
    return sum(1.0 / np.log2(r + 1) for r in hit_ranks if r <= k)


def tail_mask(popularity: np.ndarray, percentile: float = 80.0) -> np.ndarray:
    """长尾定义：train 流行度 <= 80 分位（契约规定）。"""
    thr = np.percentile(popularity, percentile)
    return popularity <= thr


def evaluate_model(
    score_fn,
    train_pos: list[set],
    targets: np.ndarray,
    n_items: int,
    topk: tuple[int, ...] = _DEFAULT_TOPK,
    exclude_seen: bool = True,
    popularity: np.ndarray | None = None,
    batch_size: int = 512,
    return_lists: bool = False,
    rerank_alpha: float = 0.0,
) -> dict:
    """全排序评估。

    参数
    ----
    score_fn : callable(users: np.ndarray) -> np.ndarray (len(users), n_items)
        返回该批用户对全部物品的原始分数。
    train_pos : list[set]，每个用户已见（需排除）的物品索引。
    targets : np.ndarray (n_users, 2) 或 (n_users,)，每用户的测试/验证目标物品。
    popularity : (n_items,) 训练集流行度，用于 avg_popularity 与 tail_coverage。
    """
    targets = np.asarray(targets)
    if targets.ndim == 2:
        targets = targets[:, 1]
    n_users = len(targets)
    topk = tuple(topk)
    kmax = max(topk)
    if rerank_alpha and (popularity is None or kmax > CANDIDATE_LIMIT):
        raise ValueError('Reranking requires popularity and K within the candidate limit')

    hits = {k: np.zeros(n_users, dtype=np.float64) for k in topk}
    ndcg = {k: np.zeros(n_users, dtype=np.float64) for k in topk}
    rec_lists = np.full((n_users, kmax), -1, dtype=np.int64)

    all_scores_finite = True
    for start in range(0, n_users, batch_size):
        end = min(start + batch_size, n_users)
        users = np.arange(start, end)
        scores = np.asarray(score_fn(users), dtype=np.float32)
        if scores.shape != (end - start, n_items):
            raise ValueError(f"score_fn 返回形状 {scores.shape}，期望 {(end - start, n_items)}")
        if not np.isfinite(scores).all():
            all_scores_finite = False
            scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        if exclude_seen:
            for local, u in enumerate(users):
                seen = train_pos[u]
                if len(seen):
                    scores[local, np.fromiter(seen, dtype=np.int64)] = -np.inf
        if rerank_alpha:
            indices, _, _ = select_and_rerank(
                np.arange(n_items), scores, popularity, rerank_alpha, kmax,
            )
            valid = np.isfinite(np.take_along_axis(scores, indices, axis=1))
            top = np.full((len(users), kmax), -1, dtype=np.int64)
            top[:, :indices.shape[1]] = np.where(valid, indices, -1)
        else:
            # 取 top-kmax（用 argpartition，避免全排序）
            part = np.argpartition(-scores, kmax - 1, axis=1)[:, :kmax]
            part_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(-part_scores, axis=1)
            top = np.take_along_axis(part, order, axis=1)
        rec_lists[start:end] = top
        for local, u in enumerate(users):
            tgt = int(targets[u])
            pos = np.flatnonzero(top[local] == tgt)
            rank = int(pos[0]) + 1 if pos.size else 10**9
            for k in topk:
                if rank <= k:
                    hits[k][u] = 1.0
                    ndcg[k][u] = 1.0 / np.log2(rank + 1)

    out: dict[str, float] = {}
    for k in topk:
        out[f"recall@{k}"] = float(hits[k].mean())
        out[f"ndcg@{k}"] = float(ndcg[k].mean())
        out[f"precision@{k}"] = float(hits[k].mean() / k)
    if not all_scores_finite:
        out["warn_nonfinite_scores"] = 1.0

    # 列表级指标
    tail = tail_mask(popularity) if popularity is not None else None
    n_tail = int(tail.sum()) if tail is not None else 0
    for k in topk:
        rec_k = rec_lists[:, :k]
        valid = rec_k[rec_k >= 0]
        distinct = np.unique(valid)
        out[f"coverage@{k}"] = float(distinct.size / n_items)
        if popularity is not None:
            out[f"avg_popularity@{k}"] = float(popularity[valid].mean()) if valid.size else 0.0
            if n_tail:
                out[f"tail_coverage@{k}"] = float(np.unique(valid[tail[valid]]).size / n_tail)
                out[f"tail_ratio@{k}"] = float(tail[valid].mean()) if valid.size else 0.0

    if return_lists:
        out["_lists"] = rec_lists
        out["_targets"] = targets
    return out


def make_matrix_score_fn(user_emb: np.ndarray, item_emb: np.ndarray):
    """由训练好的嵌入构造 score_fn。"""
    item_emb = np.asarray(item_emb, dtype=np.float32)

    def score_fn(users: np.ndarray) -> np.ndarray:
        return np.asarray(user_emb[users], dtype=np.float32) @ item_emb.T

    return score_fn


def make_popularity_score_fn(popularity: np.ndarray):
    pop = np.asarray(popularity, dtype=np.float32)

    def score_fn(users: np.ndarray):
        return np.tile(pop, (len(users), 1))

    return score_fn
