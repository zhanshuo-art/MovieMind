"""MovieLens 数据预处理：评分阈值、过滤、按时间 leave-one-out 划分、连续 ID 映射、类型多热。

运行:
    python -m data.prepare --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def read_ratings(raw_dir: str) -> pd.DataFrame:
    path = os.path.join(raw_dir, "ratings.dat")
    df = pd.read_csv(path, sep="::", engine="python", header=None,
                     names=["user_id", "movie_id", "rating", "timestamp"])
    return df


def read_movies(raw_dir: str) -> pd.DataFrame:
    path = os.path.join(raw_dir, "movies.dat")
    df = pd.read_csv(path, sep="::", engine="python", header=None,
                     names=["movie_id", "title", "genres"], encoding="latin-1")
    return df


def parse_year(title: str) -> int | None:
    if "(" in title and title.endswith(")"):
        try:
            return int(title[-5:-1])
        except ValueError:
            return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    dcfg = cfg["data"]
    raw_dir = os.path.join(root, dcfg["raw_dir"])
    out_dir = os.path.join(root, dcfg["processed_dir"])
    os.makedirs(out_dir, exist_ok=True)

    ratings = read_ratings(raw_dir)
    movies = read_movies(raw_dir)
    print(f"[raw] ratings={len(ratings)} users={ratings.user_id.nunique()} movies={movies.movie_id.nunique()}")

    # 1) 正向交互
    pos = ratings[ratings["rating"] >= dcfg["rating_threshold"]].copy()
    print(f"[pos ] rating>={dcfg['rating_threshold']}: {len(pos)}")

    # 2) 过滤（只用正向交互计数；这是划分前的数据质量过滤，不属于测试集泄漏）
    upos = pos.groupby("user_id").size()
    keep_users = set(upos[upos >= dcfg["min_user_positives"]].index)
    pos = pos[pos["user_id"].isin(keep_users)]
    ipos = pos.groupby("movie_id").size()
    keep_items = set(ipos[ipos >= dcfg["min_item_positives"]].index)
    pos = pos[pos["movie_id"].isin(keep_items)]
    # 过滤后用户正向交互可能再次不足
    upos = pos.groupby("user_id").size()
    keep_users = set(upos[upos >= dcfg["min_user_positives"]].index)
    pos = pos[pos["user_id"].isin(keep_users)].copy()
    print(f"[filt] users={pos.user_id.nunique()} movies={pos.movie_id.nunique()} inter={len(pos)}")

    # 3) 按用户时间 leave-one-out
    pos = pos.sort_values(["user_id", "timestamp"], kind="mergesort")
    pos["rank_from_end"] = pos.groupby("user_id").cumcount(ascending=False)
    test = pos[pos["rank_from_end"] == 0].copy()
    val = pos[pos["rank_from_end"] == 1].copy()
    train = pos[pos["rank_from_end"] >= 2].copy()
    assert len(val) == len(test) == pos.user_id.nunique()

    # 4) 连续 ID 映射（ID 顺序固定，保证训练与 Web 推理一致）
    users = sorted(pos["user_id"].unique())
    items = sorted(pos["movie_id"].unique())
    u2i = {u: i for i, u in enumerate(users)}
    m2i = {m: i for i, m in enumerate(items)}
    n_users, n_items = len(users), len(items)

    def to_idx(df: pd.DataFrame) -> np.ndarray:
        return np.stack([
            df["user_id"].map(u2i).to_numpy(np.int64),
            df["movie_id"].map(m2i).to_numpy(np.int64),
        ], axis=1)

    train_idx = to_idx(train)
    val_idx = to_idx(val)
    test_idx = to_idx(test)

    # 5) 稀疏训练交互矩阵 + 归一化邻接（对称归一化，LightGCN 风格）
    rows = np.concatenate([train_idx[:, 0], train_idx[:, 1] + n_users])
    cols = np.concatenate([train_idx[:, 1] + n_users, train_idx[:, 0]])
    vals = np.ones(len(rows), dtype=np.float32)
    adj = sp.coo_matrix((vals, (rows, cols)), shape=(n_users + n_items, n_users + n_items)).tocsr()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    dinv = np.zeros_like(deg)
    nz = deg > 0
    dinv[nz] = np.power(deg[nz], -0.5)
    D = sp.diags(dinv)
    norm_adj = (D @ adj @ D).astype(np.float32)

    # 6) 训练集流行度（只统计 train）
    pop = np.bincount(train_idx[:, 1], minlength=n_items).astype(np.int64)

    # 7) 类型多热（基于 movies.dat；电影元数据与划分无关，不构成泄漏）
    mov_meta = movies.set_index("movie_id")
    genre_mat = np.zeros((n_items, len(GENRES)), dtype=np.float32)
    titles, years, genre_strs = [], [], []
    for idx, mid in enumerate(items):
        row = mov_meta.loc[mid]
        t = str(row["title"])
        g = str(row["genres"]).split("|")
        for gname in g:
            if gname in GENRES:
                genre_mat[idx, GENRES.index(gname)] = 1.0
        titles.append(t)
        years.append(parse_year(t))
        genre_strs.append("|".join(g))

    item_meta = pd.DataFrame({
        "item_idx": np.arange(n_items),
        "movie_id": items,
        "title": titles,
        "year": years,
        "genres": genre_strs,
        "pop_train": pop,
    })
    item_meta.to_csv(os.path.join(out_dir, "items.csv"), index=False, encoding="utf-8")
    pd.DataFrame({"user_idx": np.arange(n_users), "user_id": users}).to_csv(
        os.path.join(out_dir, "users.csv"), index=False)

    np.savez_compressed(
        os.path.join(out_dir, "data.npz"),
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        norm_adj_data=norm_adj.data, norm_adj_indices=norm_adj.indices,
        norm_adj_indptr=norm_adj.indptr, norm_adj_shape=np.array(norm_adj.shape),
        genre_mat=genre_mat, pop=pop,
    )
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "n_users": n_users, "n_items": n_items,
            "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "n_test": int(len(test_idx)),
            "density": float(len(train_idx) / (n_users * n_items)),
            "rating_threshold": dcfg["rating_threshold"],
            "min_user_positives": dcfg["min_user_positives"],
            "min_item_positives": dcfg["min_item_positives"],
            "genres": GENRES,
            "split": dcfg["split"],
        }, f, ensure_ascii=False, indent=2)

    print(f"[ok ] users={n_users} items={n_items} train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"[ok ] density={len(train_idx)/(n_users*n_items):.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
