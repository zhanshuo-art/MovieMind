"""推荐解释：类型分布、匹配标签、分数与重排序名次变化。"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from services import data_service as ds
from ui.labels import genre_label, genre_list
from ui.model_cache import load_service
from ui.components import empty_state
from ui.theme import ACCENT, MUTED, note, plotly_layout, section


def _genre_bar(user_vec: np.ndarray, genres: list[str], highlight: list[str]) -> go.Figure:
    order = np.argsort(-user_vec)
    names = [genres[i] for i in order]
    vals = [float(user_vec[i]) for i in order]
    colors = [ACCENT if n in set(highlight) else "rgba(139,92,246,0.55)" for n in names]
    fig = go.Figure(go.Bar(x=vals, y=[genre_label(name) for name in names], orientation="h", marker_color=colors,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(**plotly_layout(
        height=380,
        title=dict(text="你的历史类型偏好分布（训练集聚合，青色 = 与推荐电影重合）"),
        xaxis=dict(title="偏好强度"),
        yaxis=dict(title="", autorange="reversed"),
    ))
    return fig


def render() -> None:
    st.markdown("### 推荐解释")

    trained = ds.trained_models()
    model_name = st.session_state.get("model_name", "ig_xrec")
    if model_name not in trained:
        model_name = trained[-1] if trained else None
    if model_name is None:
        empty_state("模型训练中 / 暂无权重", "解释页需要模型分数与流行度信息")
        return

    try:
        service = load_service(model_name)
    except Exception as exc:
        empty_state("模型载入失败", f"{type(exc).__name__}: {exc}")
        return

    user_idx = st.session_state.get("user_idx")
    genre_prefs = st.session_state.get("genre_prefs", [])
    alpha = float(st.session_state.get("rerank_alpha", 0.1)) if st.session_state.get("tail_mode") else 0.0

    if user_idx is None and not genre_prefs:
        note("当前既未指定用户，也未选择类型偏好；解释将基于电影流行度，信息有限。", warn=True)

    # ---------- 生成候选并挑选 ----------
    try:
        recs = service.recommend(
            user_idx=user_idx, genre_prefs=genre_prefs or None,
            seen_items=st.session_state.get("seen_items") or None,
            top_k=int(st.session_state.get("top_k", 10)), rerank_alpha=alpha,
        )
    except Exception as exc:
        empty_state("推荐生成失败", f"{type(exc).__name__}: {exc}")
        return

    if not recs:
        empty_state("没有可解释的推荐", "请先在偏好页调整设置")
        return

    labels = [f"#{r['rank_after']} {r['title']}" for r in recs]
    focus = st.session_state.get("focus_item")
    default = 0
    for k, r in enumerate(recs):
        if r["item_idx"] == focus:
            default = k
    pick = st.selectbox("选择要解释的推荐", labels, index=default)
    rec = recs[labels.index(pick)]
    st.session_state["focus_item"] = rec["item_idx"]

    try:
        exp = service.explain(user_idx, rec["item_idx"], genre_prefs or None)
    except Exception as exc:
        empty_state("解释生成失败", f"{type(exc).__name__}: {exc}")
        return

    # ---------- 概览 ----------
    section(rec["title"], f"第 {rec['rank_after']} 位 · {ds.MODEL_LABELS.get(model_name, model_name)}")

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.metric("原始名次", f"#{rec['rank_before']}")
    with c2:
        st.metric("重排后名次", f"#{rec['rank_after']}",
                  delta=int(rec["rank_before"] - rec["rank_after"]) if alpha else None)
    with c3:
        st.metric("模型分数", f"{rec['score']:.3f}")
    with c4:
        st.metric("类型匹配", f"{exp['match_ratio']*100:.0f}%")

    # ---------- 理由拆解 ----------
    section("推荐理由拆解", "可追溯的类型与排序依据，非因果推断")
    user_vec = (service._user_genre_profile(user_idx) if user_idx is not None
                else service._genre_pref_vector(genre_prefs))
    top = service._top_genres(user_vec, 5)

    bullets = []
    if top:
        source = "你历史上更常看的类型" if user_idx is not None else "你选的偏好类型"
        bullets.append(f"{source}：<b>{genre_list(top[:3])}</b>。")
    if exp["matched_genres"]:
        bullets.append(
            f"本片类型 <b>{genre_list(exp['item_genres'])}</b> 中，"
            f"<b style='color:{ACCENT}'>{genre_list(exp['matched_genres'])}</b> 与你的偏好重合。"
        )
    else:
        bullets.append("本片类型与你当前偏好没有重合，属于探索性推荐。")
    if alpha > 0 and rec["rank_before"] != rec["rank_after"]:
        direction = "上升" if rec["rank_after"] < rec["rank_before"] else "下降"
        bullets.append(
            f"长尾友好排序（α={alpha:.2f}）使名次从 #{rec['rank_before']} {direction}到 #{rec['rank_after']}"
            f"；该片训练集流行度 {rec['pop_train']:,}。"
        )
    elif alpha == 0:
        bullets.append("当前为基础排序，名次未受流行度惩罚影响。")

    st.markdown(
        "".join(f"<div style='margin:8px 0;font-size:14px;line-height:1.7'>• {b}</div>" for b in bullets),
        unsafe_allow_html=True,
    )

    # ---------- 图表 ----------
    section("类型偏好分布", "按训练集交互聚合，仅用于解释")
    genres = service.genres
    st.plotly_chart(_genre_bar(user_vec, genres, exp["item_genres"]),
                    use_container_width=True, config={"displayModeBar": False})

    st.markdown(
        f'<div style="font-size:12px;color:{MUTED};line-height:1.8;margin-top:8px">'
        f'{exp["score_note"]} · 类型偏好只统计训练集交互，不含验证/测试目标。'
        "</div>",
        unsafe_allow_html=True,
    )
