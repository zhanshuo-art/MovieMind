"""个性化推荐：Top-K 卡片、基础排序 / 长尾友好排序切换。"""
from __future__ import annotations

import numpy as np
import streamlit as st

from services import data_service as ds
from ui.labels import genre_list
from ui.model_cache import load_service
from ui.components import card_grid, empty_state, metric_tiles
from ui.state import bind_widget
from ui.theme import MUTED, note, section


def _guard(model_name: str):
    if model_name not in ds.trained_models():
        empty_state(
            "模型训练中 / 暂无权重",
            f"{ds.MODEL_LABELS.get(model_name, model_name)} 的 checkpoints 尚未生成，"
            "请先运行 training/train.py",
        )
        return None
    try:
        return load_service(model_name)
    except FileNotFoundError as exc:
        empty_state("模型文件缺失", str(exc))
        return None
    except Exception as exc:  # 载入失败不应炸掉整个页面
        empty_state("模型载入失败", f"{type(exc).__name__}: {exc}")
        return None


@st.fragment
def render() -> None:
    st.markdown("### 个性化推荐")

    model_name = st.session_state.get("model_name", "ig_xrec")
    if model_name not in ds.trained_models():
        trained = ds.trained_models()
        if not trained:
            empty_state("模型训练中 / 暂无权重", "尚未检测到任何已训练的 checkpoint")
            return
        model_name = trained[-1]
        st.session_state["model_name"] = model_name

    user_idx = st.session_state.get("user_idx")
    genre_prefs = st.session_state.get("genre_prefs", [])
    seen = st.session_state.get("seen_items", [])
    top_k = int(st.session_state.get("top_k", 10))
    tail = bool(st.session_state.get("tail_mode", False))
    alpha = float(st.session_state.get("rerank_alpha", 0.1)) if tail else 0.0

    # ---------- 控制条 ----------
    c1, c2, c3, c4 = st.columns([2, 1.4, 1.4, 1.6], gap="medium")
    with c1:
        st.markdown(
            f'<div class="mm-label">模型</div>'
            f'<div class="mm-h2">{ds.MODEL_LABELS.get(model_name, model_name)}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        ident = "冷启动" if user_idx is None else f"用户 {user_idx}"
        st.markdown(
            f'<div class="mm-label">身份</div>'
            f'<div class="mm-h2">{ident}</div>',
            unsafe_allow_html=True,
        )
    with c3:
        mode = f"长尾友好 α={alpha:.2f}" if tail else "基础排序"
        st.markdown(
            f'<div class="mm-label">排序模式</div>'
            f'<div class="mm-h2">{mode}</div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.toggle("长尾友好排序", **bind_widget("rec_tail", "tail_mode"))
    if tail:
        st.caption("在最相关的 100 部未看电影中，降低热门电影的排名优势。")
        st.slider("长尾排序强度 α", 0.0, 0.3, step=0.05,
                  **bind_widget("rec_alpha", "rerank_alpha"))

    if not genre_prefs and user_idx is None:
        note("尚未设置任何偏好：当前按人群热门排序展示。前往「偏好设置」选择类型可获得个性化结果。", warn=True)
    elif genre_prefs:
        st.markdown(
            f'<div style="font-size:12.5px;color:{MUTED};margin:8px 0 4px">'
            f'偏好类型：{genre_list(genre_prefs)}</div>',
            unsafe_allow_html=True,
        )

    service = _guard(model_name)
    if service is None:
        return

    # ---------- 生成推荐 ----------
    try:
        recs = service.recommend(
            user_idx=user_idx,
            genre_prefs=genre_prefs or None,
            seen_items=seen or None,
            top_k=top_k,
            rerank_alpha=alpha if tail else 0.0,
        )
    except Exception as exc:
        empty_state("推荐生成失败", f"{type(exc).__name__}: {exc}")
        return

    if not recs:
        empty_state("没有可推荐的电影", "候选集可能被已看列表完全排除")
        return

    # ---------- 概览指标 ----------
    pops = np.array([r.get("pop_train", 0) for r in recs], dtype=float)
    threshold = service.ds.tail_threshold()
    tail_cnt = int(np.count_nonzero(pops <= threshold))
    moved = sum(1 for r in recs if r["rank_before"] != r["rank_after"])
    metric_tiles([
        (str(len(recs)), "推荐条数"),
        (f"{pops.mean():.0f}", "平均训练流行度"),
        (str(tail_cnt), "长尾电影数"),
        (str(moved), "名次变动条数"),
    ])

    section(
        f"为你推荐 · 前 {top_k} 部",
        f"{ds.MODEL_LABELS.get(model_name, model_name)} · {'长尾友好排序' if tail else '基础排序'}",
    )

    match = genre_prefs or (
        service._top_genres(service._user_genre_profile(user_idx), 5) if user_idx is not None else []
    )
    for rec in recs:
        rec["is_tail"] = rec.get("pop_train", 0) <= threshold
    card_grid(recs, cols=5, match_genres=match)

