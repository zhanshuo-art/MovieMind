"""推荐服务层：UI 只依赖本模块，不直接碰模型与 numpy 细节。

接口严格按 INTERFACES.md：
    RecommendationService.load(model_name)
    .recommend(user_idx, genre_prefs, seen_items, top_k, rerank_alpha) -> list[dict]
    .item_detail(item_idx) -> dict
    .explain(user_idx, item_idx, genre_prefs) -> dict

冷启动（无 user_idx 或无历史）：用类型多热做内容打分 + 流行度先验。
不把模型点积分数解释为概率。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.evaluate import embeddings_from_checkpoint
from models import MODEL_REGISTRY
from recommender.reranker import rerank_with_ranks
from training.data import PROJECT_ROOT, load_dataset

GRAPH_MODELS = {"lightgcn", "xsim_gcl", "ig_xrec"}
DEFAULT_MODEL = "ig_xrec"


class RecommendationService:
    def __init__(self, ds, model_name: str, user_emb: np.ndarray,
                 item_emb: np.ndarray, ckpt: dict):
        self.ds = ds
        self.model_name = model_name
        self.user_emb = user_emb
        self.item_emb = item_emb
        self.ckpt = ckpt
        self.items = ds.items_df.copy()
        self.genres = list(ds.genres)
        self.pop = ds.pop_train
        # 每部电影的归一化类型向量，用于解释与冷启动
        gm = ds.genre_matrix.copy()
        norms = np.linalg.norm(gm, axis=1, keepdims=True)
        self.genre_unit = gm / np.where(norms > 0, norms, 1.0)
        self._user_items = [set(row.tolist()) for row in ds.train_by_user]
        self._baseline_pop_rank = np.argsort(-self.pop)

    # ---------- 构造 ----------
    @classmethod
    def load(cls, model_name: str = DEFAULT_MODEL, tag: str = "2024",
             data_dir: str = "data/processed/ml1m") -> "RecommendationService":
        ckpt_path = PROJECT_ROOT / "checkpoints" / f"{model_name}_{tag}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"模型权重不存在：{ckpt_path.name}（请先运行 training/train.py --model {model_name}）"
            )
        ds = load_dataset(data_dir)
        ue, ie, ckpt = embeddings_from_checkpoint(model_name, ckpt_path, ds)
        return cls(ds, model_name, ue, ie, ckpt)

    @staticmethod
    def available_models(tag: str = "2024") -> list[str]:
        ckpt_dir = PROJECT_ROOT / "checkpoints"
        if not ckpt_dir.exists():
            return []
        return sorted(name for name in MODEL_REGISTRY if (ckpt_dir / f"{name}_{tag}.pt").is_file())

    # ---------- 内部工具 ----------
    def _genre_pref_vector(self, genre_prefs: list[str] | None) -> np.ndarray:
        vec = np.zeros(len(self.genres), dtype=np.float32)
        if not genre_prefs:
            return vec
        name_to_idx = {g: k for k, g in enumerate(self.genres)}
        for g in genre_prefs:
            if g in name_to_idx:
                vec[name_to_idx[g]] = 1.0
        return vec

    def _validate_user(self, user_idx: int | None) -> None:
        if user_idx is not None and not 0 <= user_idx < self.ds.n_users:
            raise IndexError(f"user_idx 越界：{user_idx}")

    def _user_genre_profile(self, user_idx: int) -> np.ndarray:
        items = np.fromiter(self._user_items[user_idx], dtype=np.int64)
        if items.size == 0:
            return np.zeros(len(self.genres), dtype=np.float32)
        return self.ds.genre_matrix[items].mean(axis=0)

    def _top_genres(self, vec: np.ndarray, k: int = 3) -> list[str]:
        if vec.max(initial=0) <= 0:
            return []
        order = np.argsort(-vec)[:k]
        return [self.genres[i] for i in order if vec[i] > 0]

    def _candidate_scores(self, user_idx: int | None,
                          pref_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (item_idx, scores)。

        - 有 user_idx 且有训练历史：用协同嵌入点积。
        - 否则：内容打分 = 偏好类型与电影类型的匹配度 × 常数 + 流行度小幅先验。
        """
        n_items = self.ds.n_items
        item_idx = np.arange(n_items)
        if user_idx is not None and 0 <= user_idx < self.ds.n_users and self._user_items[user_idx]:
            scores = np.einsum("ij,j->i", self.item_emb, self.user_emb[user_idx])
        else:
            content = np.einsum("ij,j->i", self.genre_unit, pref_vec) if pref_vec.any() else np.zeros(n_items, np.float32)
            if not pref_vec.any():
                # 完全无信息：退回流行度排序（明确标注为冷启动热门）
                scores = np.log1p(self.pop).astype(np.float32)
            else:
                # 内容匹配为主（0~1），流行度只做微弱平手裁决
                scores = content + 0.05 * np.log1p(self.pop) / np.log1p(self.pop.max())
        return item_idx, scores.astype(np.float32)

    def _reason(self, user_idx: int | None, item_idx: int, pref_vec: np.ndarray,
                item_genres: list[str], rank_before: int, rank_after: int) -> str:
        parts: list[str] = []
        user_vec = (self._user_genre_profile(user_idx) if user_idx is not None
                    else pref_vec)
        top = self._top_genres(user_vec, 2)
        overlap = [g for g in item_genres if g in top]
        if overlap:
            parts.append(f"与你常看的{'、'.join(overlap)}类型匹配")
        if user_idx is not None:
            parts.append("基于你已评分电影的学习表示")
        elif pref_vec.any():
            parts.append("按你选择的偏好类型做内容匹配（冷启动）")
        else:
            parts.append("尚未设置偏好，按训练集流行度推荐")
        if rank_after < rank_before:
            parts.append(f"长尾友好排序后从第 {rank_before} 位升至第 {rank_after} 位")
        elif rank_after > rank_before:
            parts.append(f"长尾友好排序后从第 {rank_before} 位降至第 {rank_after} 位")
        return "；".join(parts)

    # ---------- 对外接口 ----------
    def recommend(self, user_idx: int | None, genre_prefs: list[str] | None = None,
                  seen_items: list[int] | None = None, top_k: int = 10,
                  rerank_alpha: float = 0.0) -> list[dict]:
        self._validate_user(user_idx)
        top_k = int(max(1, min(top_k, 100)))
        pref_vec = self._genre_pref_vector(genre_prefs)
        if user_idx is not None and not pref_vec.any():
            pref_vec = self._user_genre_profile(user_idx)

        item_idx, scores = self._candidate_scores(user_idx, pref_vec)

        # 排除已见：显式 seen_items ∪ 用户训练历史（有 user_idx 时）
        mask = np.zeros(self.ds.n_items, dtype=bool)
        if user_idx is not None and 0 <= user_idx < self.ds.n_users:
            hist = np.fromiter(self._user_items[user_idx], dtype=np.int64)
            if hist.size:
                mask[hist] = True
        if seen_items:
            valid = [int(s) for s in seen_items if 0 <= int(s) < self.ds.n_items]
            if valid:
                mask[np.asarray(valid)] = True
        avail = ~mask
        if avail.sum() == 0:
            raise ValueError("所有候选电影都被排除了，请减少已看列表")

        cand_idx = item_idx[avail]
        cand_scores = scores[avail]
        ranked = rerank_with_ranks(cand_idx, cand_scores, self.pop, rerank_alpha, top_k)

        out = []
        for r in ranked:
            row = self.items.iloc[r["item_idx"]]
            genres = str(row["genres"]).split("|") if isinstance(row["genres"], str) else []
            out.append({
                "item_idx": int(r["item_idx"]),
                "title": str(row["title"]),
                "genres": genres,
                "year": int(row["year"]) if not pd.isna(row["year"]) else None,
                "score": round(float(r["score"]), 4),
                "rank_before": int(r["rank_before"]),
                "rank_after": int(r["rank_after"]),
                "reason": self._reason(user_idx, r["item_idx"], pref_vec, genres,
                                       r["rank_before"], r["rank_after"]),
                "pop_train": int(self.pop[r["item_idx"]]),
            })
        return out

    def item_detail(self, item_idx: int) -> dict:
        if not 0 <= int(item_idx) < self.ds.n_items:
            raise IndexError(f"item_idx 越界：{item_idx}")
        row = self.items.iloc[int(item_idx)]
        genres = str(row["genres"]).split("|") if isinstance(row["genres"], str) else []
        return {
            "item_idx": int(item_idx),
            "movie_id": int(row["movie_id"]) if not pd.isna(row["movie_id"]) else None,
            "title": str(row["title"]),
            "year": int(row["year"]) if not pd.isna(row["year"]) else None,
            "genres": genres,
            "pop_train": int(self.pop[int(item_idx)]),
            "pop_rank": int(np.where(self._baseline_pop_rank == int(item_idx))[0][0]) + 1,
            "is_tail": bool(self.pop[int(item_idx)] <= np.percentile(self.pop, 80)),
        }

    def explain(self, user_idx: int | None, item_idx: int,
                genre_prefs: list[str] | None = None) -> dict:
        self._validate_user(user_idx)
        detail = self.item_detail(item_idx)
        pref_vec = self._genre_pref_vector(genre_prefs)
        user_vec = (self._user_genre_profile(user_idx) if user_idx is not None else pref_vec)
        top_user_genres = self._top_genres(user_vec, 5)
        overlap = [g for g in detail["genres"] if g in top_user_genres]
        match_ratio = (len(overlap) / len(detail["genres"])) if detail["genres"] else 0.0

        score = None
        if user_idx is not None and 0 <= user_idx < self.ds.n_users:
            score = float(self.user_emb[user_idx] @ self.item_emb[int(item_idx)])

        return {
            "item_idx": int(item_idx),
            "title": detail["title"],
            "user_top_genres": top_user_genres,
            "item_genres": detail["genres"],
            "matched_genres": overlap,
            "match_ratio": round(float(match_ratio), 3),
            "model_score": None if score is None else round(score, 4),
            "score_note": "模型点积分数，仅用于相对排序，不代表观看概率",
            "pop_train": detail["pop_train"],
            "is_tail": detail["is_tail"],
        }
