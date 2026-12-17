"""用户偏好设置：类型偏好、指定已有用户或冷启动、已看电影。"""
from __future__ import annotations

import streamlit as st

from services import data_service as ds
from ui.components import chip_line
from ui.labels import genre_label
from ui.state import bind_widget
from ui.theme import MUTED, note, section


def render() -> None:
    st.markdown("### 用户偏好设置")
    st.markdown(
        f'<div style="font-size:13.5px;color:{MUTED};margin-bottom:18px">'
        "系统有两种使用方式：指定一个 MovieLens 已有用户（走协同过滤表示），"
        "或不选用户、只凭类型偏好冷启动（走内容匹配）。</div>",
        unsafe_allow_html=True,
    )

    stats = ds.dataset_stats()
    genres = stats.get("genres", [])
    users_df = ds.users()
    items = ds.items()

    section("① 你的身份", "已有用户按历史推荐；新用户按类型推荐")
    col_a, col_b = st.columns([2, 3], gap="large")

    with col_a:
        options = ["新用户（不选历史用户）"] + (
            [f"用户 {int(u)}" for u in users_df["user_idx"]] if users_df is not None else []
        )
        current = st.session_state["user_idx"]
        label = f"用户 {current}" if current is not None else options[0]
        st.selectbox("选择用户", options, **bind_widget(
            "pref_user_choice", "user_idx", label if label in options else options[0],
            lambda x: int(x.split()[-1]) if x.startswith("用户 ") else None,
        ))

        if st.session_state["user_idx"] is None:
            note("新用户片单主要按类型匹配，兼顾电影流行度。")
        else:
            st.markdown(
                f'<div class="mm-note">已加载用户 <b>{st.session_state["user_idx"]}</b> 的训练交互；'
                "推荐时会自动排除该用户训练集中已看过的电影。</div>",
                unsafe_allow_html=True,
            )

    with col_b:
        prefs = st.multiselect(
            "喜欢的电影类型（可多选）",
            genres,
            format_func=genre_label,
            placeholder="请选择电影类型",
            **bind_widget("pref_genres", "genre_prefs"),
        )
        if prefs:
            st.markdown(
                f'<div style="margin-top:6px">'
                f'<span style="font-size:12px;color:{MUTED}">已选：</span>'
                f'<div class="mm-chips" style="display:inline-flex">{chip_line(prefs)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="font-size:12px;color:{MUTED};margin-top:6px">'
                "不选类型时，冷启动将退回热门电影排序。</div>",
                unsafe_allow_html=True,
            )

    section("② 已经看过的电影", "这些电影不会出现在推荐结果中")
    if items is not None:
        title_map = {
            f"{row.title} ({int(row.item_idx)})": int(row.item_idx)
            for row in items.itertuples()
        }
        labels = sorted(title_map.keys())
        selected = set(st.session_state["seen_items"])
        st.multiselect(
            "搜索并添加已看电影（可选）",
            labels,
            placeholder="输入片名关键词搜索",
            help="按电影原名搜索",
            **bind_widget("pref_seen", "seen_items",
                          [label for label in labels if title_map[label] in selected],
                          lambda choices: [title_map[label] for label in choices]),
        )
        st.caption(f"当前已看 {len(st.session_state['seen_items'])} 部")
    else:
        st.caption("暂无电影元数据")

    section("③ 模型与排序", "与推荐页联动")
    c1, c2, c3 = st.columns(3, gap="medium")
    trained = ds.trained_models()
    with c1:
        sel = [m for m in ds.MODEL_ORDER if m in trained] or ["ig_xrec"]
        current = st.session_state["model_name"]
        st.selectbox(
            "推荐模型", sel,
            format_func=lambda m: ds.MODEL_LABELS.get(m, m),
            **bind_widget("pref_model", "model_name", current if current in sel else sel[0]),
        )
        if not trained:
            st.caption("暂无已训练权重")
    with c2:
        st.radio("推荐条数", [10, 20], horizontal=True,
                 **bind_widget("pref_topk", "top_k"))
    with c3:
        tail_on = st.toggle("长尾友好排序", **bind_widget("pref_tail", "tail_mode"))
        if tail_on:
            st.slider("长尾排序强度 α", 0.0, 0.3, step=0.05,
                      **bind_widget("pref_alpha", "rerank_alpha"))

    st.caption("设置自动生效，可直接从侧栏打开个性化推荐。")
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("前往推荐 →", type="primary"):
        st.switch_page(st.session_state.get("_rec_page", "app.py"))
