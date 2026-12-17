"""数据加载与无泄漏校验。"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from training.data import (
    build_norm_adj_from_pairs,
    build_user_genre_profile,
    load_dataset,
)


def test_shapes_and_counts():
    ds = load_dataset()
    assert ds.n_users == 6034
    assert ds.n_items == 3125
    assert ds.n_train == 562308
    assert ds.val_pairs.shape == (6034, 2)
    assert ds.test_pairs.shape == (6034, 2)
    assert ds.genre_matrix.shape == (3125, 18)
    assert len(ds.genres) == 18


def test_no_leakage_val_test_not_in_train():
    ds = load_dataset()
    train_set = {tuple(p) for p in ds.train_pairs.tolist()}
    for pairs in (ds.val_pairs, ds.test_pairs):
        for u, i in pairs.tolist():
            assert (u, i) not in train_set, f"泄漏：用户 {u} 的物品 {i} 同时出现在训练集"


def test_pop_is_train_only_count():
    ds = load_dataset()
    counts = np.bincount(ds.train_pairs[:, 1], minlength=ds.n_items)
    assert np.array_equal(counts, ds.pop_train)


def test_adjacency_symmetric_and_normalized():
    ds = load_dataset()
    adj = ds.norm_adj
    dense = adj.to_dense().numpy()
    assert np.allclose(dense, dense.T, atol=1e-6)
    deg = dense.sum(axis=1)
    # 对称归一化后每行和 = sqrt(deg_i) * sum_j (1/sqrt(deg_i deg_j))*... 不为 1；
    # 验证底部公式：A_ij = 1/sqrt(d_i d_j)
    pos = np.argwhere(np.abs(dense) > 0)
    raw = np.bincount(ds.train_pairs[:, 0], minlength=ds.n_users)
    item_deg = np.bincount(ds.train_pairs[:, 1], minlength=ds.n_items)
    degs = np.concatenate([raw, item_deg]).astype(np.float64)
    for r, c in pos[:200]:
        expected = 1.0 / np.sqrt(degs[r] * degs[c])
        assert abs(dense[r, c] - expected) < 1e-5


def test_adjacency_matches_rebuilt():
    ds = load_dataset()
    rebuilt = build_norm_adj_from_pairs(ds.n_users, ds.n_items, ds.train_pairs)
    a = ds.norm_adj.to_dense().numpy()
    b = rebuilt.toarray()
    assert np.allclose(a, b, atol=1e-6)


def test_user_genre_profile():
    ds = load_dataset()
    prof = build_user_genre_profile(ds.train_by_user, ds.genre_matrix)
    assert prof.shape == (ds.n_users, 18)
    assert np.all(prof >= 0)
    norms = np.linalg.norm(prof, axis=1)
    assert np.all(norms[norms > 0] <= 1.0 + 1e-5)
    # 用户 0 的 profile 必须等于其训练物品类型均值（归一化前）
    items = ds.train_by_user[0]
    raw = ds.genre_matrix[items].mean(axis=0)
    expected = raw / (np.linalg.norm(raw) + 1e-12)
    assert np.allclose(prof[0], expected, atol=1e-5)


def test_tail_threshold():
    ds = load_dataset()
    thr = ds.tail_threshold()
    assert (ds.pop_train <= thr).sum() > ds.n_items * 0.6
