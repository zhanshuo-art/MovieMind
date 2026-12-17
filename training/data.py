"""数据加载与图构建（训练/评估共用，严格不接触 val/test 交互）。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Dataset:
    n_users: int
    n_items: int
    n_genres: int
    genres: list[str]
    train_pairs: np.ndarray          # (n_train, 2) int64
    val_pairs: np.ndarray            # (n_users, 2)
    test_pairs: np.ndarray           # (n_users, 2)
    pop_train: np.ndarray            # (n_items,) int64
    genre_matrix: np.ndarray         # (n_items, n_genres) float32
    norm_adj: torch.Tensor           # 稀疏 CSR 张量 (n_users+n_items)^2
    train_by_user: list[np.ndarray]  # 每用户训练正样本 item 索引
    items_df: pd.DataFrame
    meta: dict

    @property
    def n_train(self) -> int:
        return int(self.train_pairs.shape[0])

    def tail_threshold(self) -> float:
        return float(np.percentile(self.pop_train, 80))


def _load_meta(processed: Path) -> dict:
    with open(processed / "meta.json", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(processed_dir: str | Path = "data/processed/ml1m") -> Dataset:
    processed = Path(processed_dir)
    if not processed.is_absolute():
        processed = PROJECT_ROOT / processed
    meta = _load_meta(processed)

    z = np.load(processed / "data.npz")
    train_pairs = z["train_idx"].astype(np.int64)
    val_pairs = z["val_idx"].astype(np.int64)
    test_pairs = z["test_idx"].astype(np.int64)
    pop = z["pop"].astype(np.int64)
    genre_mat = z["genre_mat"].astype(np.float32)

    n_users, n_items = int(meta["n_users"]), int(meta["n_items"])

    norm_adj = csr_components_to_coo(
        z["norm_adj_indptr"], z["norm_adj_indices"], z["norm_adj_data"],
        tuple(int(x) for x in z["norm_adj_shape"]),
    )

    train_by_user = [np.empty(0, dtype=np.int64) for _ in range(n_users)]
    order = np.argsort(train_pairs[:, 0], kind="stable")
    sorted_pairs = train_pairs[order]
    bounds = np.searchsorted(sorted_pairs[:, 0], np.arange(n_users + 1))
    for u in range(n_users):
        train_by_user[u] = sorted_pairs[bounds[u]:bounds[u + 1], 1]

    items_df = pd.read_csv(processed / "items.csv", encoding="utf-8")

    return Dataset(
        n_users=n_users,
        n_items=n_items,
        n_genres=int(genre_mat.shape[1]),
        genres=list(meta["genres"]),
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        pop_train=pop,
        genre_matrix=genre_mat,
        norm_adj=norm_adj,
        train_by_user=train_by_user,
        items_df=items_df,
        meta=meta,
    )


def csr_components_to_coo(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, shape: tuple[int, int]
) -> torch.Tensor:
    """把 npz 里的 CSR 分量还原为 PyTorch 稀疏 COO 张量（已 coalesce）。"""
    indptr = indptr.astype(np.int64)
    indices = indices.astype(np.int64)
    rows = np.repeat(np.arange(shape[0], dtype=np.int64), np.diff(indptr))
    coo = torch.sparse_coo_tensor(
        torch.from_numpy(np.stack([rows, indices])),
        torch.from_numpy(data.astype(np.float32)),
        size=shape,
    )
    return coo.coalesce()


def build_user_genre_profile(
    train_by_user: list[np.ndarray], genre_matrix: np.ndarray
) -> np.ndarray:
    """用户类型偏好（仅训练集）：历史物品类型多热的均值，L2 归一化。"""
    n_users = len(train_by_user)
    n_genres = genre_matrix.shape[1]
    prof = np.zeros((n_users, n_genres), dtype=np.float32)
    for u, items in enumerate(train_by_user):
        if items.size:
            prof[u] = genre_matrix[items].mean(axis=0)
    norms = np.linalg.norm(prof, axis=1, keepdims=True)
    prof = prof / np.where(norms > 0, norms, 1.0)
    return prof


def build_norm_adj_from_pairs(
    n_users: int, n_items: int, pairs: np.ndarray
) -> sp.csr_matrix:
    """独立构造对称归一化邻接（用于单元测试与一致性校验）。"""
    rows = np.concatenate([pairs[:, 0], pairs[:, 1] + n_users])
    cols = np.concatenate([pairs[:, 1] + n_users, pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.float32)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(n_users + n_items,) * 2).tocsr()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    dinv = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
    dmat = sp.diags(dinv)
    return (dmat @ adj @ dmat).tocsr()
