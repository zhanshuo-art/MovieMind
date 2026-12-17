"""指标函数单元测试（精确数值 + 边界）。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from evaluation.metrics import evaluate_model, make_matrix_score_fn, tail_mask


def fixed_score_fn(scores: np.ndarray):
    def fn(users: np.ndarray):
        return scores[users]
    return fn


@pytest.fixture
def toy():
    # 2 用户 / 4 物品
    scores = np.array([
        [0.1, 0.9, 0.5, 0.2],   # user0 排序 1,2,0,3
        [0.7, 0.1, 0.2, 0.3],   # user1 排序 0,3,2,1
    ], dtype=np.float32)
    targets = np.array([[0, 2], [1, 3]])   # [user_idx, item_idx]
    train_pos = [{0, 1, 2, 3} - {0, 1, 2, 3}] if False else [set(), set()]
    pop = np.array([10, 5, 1, 1])
    return scores, targets, train_pos, pop


def test_recall_and_ndcg_exact(toy):
    scores, targets, train_pos, pop = toy
    m = evaluate_model(fixed_score_fn(scores), train_pos, targets, n_items=4,
                       topk=(1, 2, 4), popularity=pop)
    assert m["recall@1"] == pytest.approx(0.0)
    assert m["recall@2"] == pytest.approx(1.0)
    assert m["recall@4"] == pytest.approx(1.0)
    # 两个用户命中位置都是第 2 名
    assert m["ndcg@2"] == pytest.approx(1.0 / math.log2(3))
    assert m["ndcg@1"] == pytest.approx(0.0)
    assert m["precision@2"] == pytest.approx(0.5)
    assert m["precision@4"] == pytest.approx(0.25)


def test_coverage_and_popularity(toy):
    scores, targets, train_pos, pop = toy
    m = evaluate_model(fixed_score_fn(scores), train_pos, targets, n_items=4,
                       topk=(2,), popularity=pop)
    # user0 推荐 {1,2}，user1 推荐 {0,3} → 覆盖全部 4 部
    assert m["coverage@2"] == pytest.approx(1.0)
    # 平均流行度 = ((5+1)/2 + (10+1)/2)/2
    assert m["avg_popularity@2"] == pytest.approx(((5 + 1) / 2 + (10 + 1) / 2) / 2)


def test_tail_mask_definition():
    pop = np.array([10, 5, 1, 1])
    thr = np.percentile(pop, 80)
    assert tail_mask(pop).tolist() == [p <= thr for p in pop.tolist()]


def test_exclude_seen_changes_ranking(toy):
    scores, targets, _, pop = toy
    # user0 已看 item1（原本第一名），排除后 item2 升到第一
    m = evaluate_model(fixed_score_fn(scores), [{1}, set()], targets, n_items=4,
                       topk=(1,), popularity=pop)
    assert m["recall@1"] == pytest.approx(0.5)   # 仅 user0 命中
    assert m["ndcg@1"] == pytest.approx(0.5)


def test_no_exclude_seen_option(toy):
    scores, targets, _, pop = toy
    m = evaluate_model(fixed_score_fn(scores), [{1}, set()], targets, n_items=4,
                       topk=(1,), exclude_seen=False, popularity=pop)
    assert m["recall@1"] == pytest.approx(0.0)


def test_handles_nan_and_shape_errors(toy):
    scores, targets, train_pos, pop = toy
    bad = scores.copy()
    bad[0, 0] = np.nan
    m = evaluate_model(fixed_score_fn(bad), train_pos, targets, n_items=4,
                       topk=(2,), popularity=pop)
    assert m["warn_nonfinite_scores"] == 1.0
    assert 0.0 <= m["recall@2"] <= 1.0

    with pytest.raises(ValueError):
        evaluate_model(lambda u: np.zeros((len(u), 3)), train_pos, targets, n_items=4, topk=(2,))


def test_single_user_single_item():
    m = evaluate_model(lambda u: np.ones((len(u), 1)), [set()], np.array([[0, 0]]),
                       n_items=1, topk=(1,), popularity=np.array([3]))
    assert m["recall@1"] == 1.0
    assert m["ndcg@1"] == 1.0
    assert m["coverage@1"] == 1.0


def test_make_matrix_score_fn():
    ue = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ie = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    fn = make_matrix_score_fn(ue, ie)
    out = fn(np.array([0, 1]))
    assert out.shape == (2, 2)
    assert out[0, 0] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(0.0)
