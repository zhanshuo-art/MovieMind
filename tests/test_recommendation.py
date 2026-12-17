"""重排序与推荐服务测试。"""
from __future__ import annotations

import numpy as np
import pytest

from recommender.reranker import popularity_penalty, rerank_scores, rerank_with_ranks


def test_penalty_formula():
    pop = np.array([0, 1, 99])
    pen = popularity_penalty(pop, 0.1)
    assert pen[0] == pytest.approx(0.0)
    assert pen[1] == pytest.approx(0.1 * np.log(2))
    assert pen[2] == pytest.approx(0.1 * np.log(100))


def test_alpha_zero_keeps_order():
    items = np.array([0, 1, 2])
    scores = np.array([0.9, 0.5, 0.1], dtype=np.float32)
    out = rerank_with_ranks(items, scores, np.array([100, 1, 1]), alpha=0.0, top_k=3)
    assert [r["item_idx"] for r in out] == [0, 1, 2]
    assert [r["rank_after"] for r in out] == [1, 2, 3]
    for r in out:
        assert r["rank_before"] == r["rank_after"]


def test_penalty_promotes_tail_item():
    # item0 热门且分数高；item1 长尾且分数略低
    items = np.array([0, 1])
    scores = np.array([1.00, 0.95], dtype=np.float32)
    pop = np.array([2808, 5])
    out = rerank_with_ranks(items, scores, pop, alpha=0.2, top_k=2)
    assert out[0]["item_idx"] == 1, "长尾友好排序应把长尾片提到第一"
    assert out[0]["rank_before"] == 2 and out[0]["rank_after"] == 1
    assert out[1]["item_idx"] == 0
    assert out[1]["rank_before"] == 1 and out[1]["rank_after"] == 2


def test_rerank_scores_alignment():
    items = np.array([5, 9, 2])
    scores = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    pop = np.arange(10)
    out = rerank_scores(items, scores, pop, alpha=0.1)
    expected = scores - 0.1 * np.log1p(pop[items])
    assert np.allclose(out, expected, atol=1e-6)


# ---------------- 推荐服务（需要已训练权重） ----------------
@pytest.fixture(scope="module")
def service():
    from services.recommendation_service import RecommendationService
    available = RecommendationService.available_models()
    if not available:
        pytest.skip("尚无 checkpoints，跳过推荐服务测试")
    return RecommendationService.load(available[0])


def test_recommend_shape_and_fields(service):
    recs = service.recommend(user_idx=0, top_k=10)
    assert len(recs) == 10
    keys = {"item_idx", "title", "genres", "year", "score",
            "rank_before", "rank_after", "reason"}
    assert keys <= set(recs[0].keys())
    assert [r["rank_after"] for r in recs] == list(range(1, 11))
    # 分数单调不增（基础排序时）
    base = service.recommend(user_idx=0, top_k=10, rerank_alpha=0.0)
    scores = [r["score"] for r in base]
    assert all(scores[i] >= scores[i + 1] - 1e-6 for i in range(len(scores) - 1))


def test_recommend_excludes_seen(service):
    hist = sorted(service.ds.train_by_user[0].tolist())[:5]
    recs = service.recommend(user_idx=0, top_k=20)
    got = {r["item_idx"] for r in recs}
    assert not (got & set(hist)), "推荐结果不应包含用户训练集已看过的电影"

    extra = [i for i in range(service.ds.n_items) if i not in service.ds.train_by_user[0]][:3]
    recs2 = service.recommend(user_idx=0, seen_items=extra, top_k=20)
    assert not ({r["item_idx"] for r in recs2} & set(extra))


def test_cold_start_with_genres(service):
    recs = service.recommend(user_idx=None, genre_prefs=["Sci-Fi"], top_k=10)
    assert len(recs) == 10
    # 冷启动应明显偏向所选类型
    hit = sum(1 for r in recs if "Sci-Fi" in r["genres"])
    assert hit >= 6, f"冷启动仅命中 {hit}/10 部 Sci-Fi"


def test_item_detail_and_bounds(service):
    d = service.item_detail(0)
    assert {"item_idx", "title", "genres", "year", "pop_train"} <= set(d.keys())
    with pytest.raises(IndexError):
        service.item_detail(service.ds.n_items)
    with pytest.raises(IndexError):
        service.item_detail(-1)


def test_explain_fields(service):
    e = service.explain(0, 1, None)
    assert {"user_top_genres", "item_genres", "matched_genres", "match_ratio",
            "model_score", "score_note"} <= set(e.keys())
    assert 0.0 <= e["match_ratio"] <= 1.0


def test_top_k_clamped(service):
    assert len(service.recommend(user_idx=0, top_k=0)) >= 1
    assert len(service.recommend(user_idx=0, top_k=500)) <= 100


def test_empty_preferences_use_popularity(service):
    records = service.recommend(None, [], top_k=10)
    assert len(records) == 10
    assert records[0]["item_idx"] == int(service.ds.pop_train.argmax())
    assert "按训练集流行度推荐" in records[0]["reason"]


@pytest.mark.parametrize("user_idx", [-1, 6034])
def test_invalid_user_is_rejected(service, user_idx):
    with pytest.raises(IndexError):
        service.recommend(user_idx)
    with pytest.raises(IndexError):
        service.explain(user_idx, 0)


def test_missing_checkpoint(tmp_path, monkeypatch):
    from services import recommendation_service

    monkeypatch.setattr(recommendation_service, "PROJECT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        recommendation_service.RecommendationService.load("ig_xrec")


def test_two_stage_reranking_excludes_seen_and_limits_candidates():
    from evaluation.metrics import evaluate_model
    from recommender.reranker import CANDIDATE_LIMIT

    scores = np.linspace(1.0, 0.5, CANDIDATE_LIMIT + 3, dtype=np.float32)
    pop = np.full(scores.size, 1000)
    pop[-1] = 0
    available = np.arange(1, scores.size)
    online = rerank_with_ranks(available, scores[available], pop, alpha=0.2, top_k=10)
    offline = evaluate_model(
        lambda users: scores[None, :].copy(), [{0}], np.array([scores.size - 1]),
        scores.size, topk=(10,), popularity=pop, rerank_alpha=0.2, return_lists=True,
    )
    assert [row["item_idx"] for row in online] == offline["_lists"][0].tolist()
    assert all(0 < row["item_idx"] <= CANDIDATE_LIMIT for row in online)
    assert offline["recall@10"] == 0.0
