"""首页：推荐入口、热门电影与数据集概览。"""
from __future__ import annotations

import streamlit as st

from services import data_service as ds
from ui.components import empty_state, poster_content, scroll_row
from ui.theme import section, stat_row


def render() -> None:
    items = ds.items()
    records = [] if items is None else [
        {"item_idx": int(row.item_idx), "title": row.title, "genres": row.genre_list}
        for row in items.nlargest(12, "pop_train").itertuples()
    ]
    covers = []
    for movie in records[:5]:
        style, content = poster_content(movie["item_idx"], movie["title"])
        covers.append(f'<div class="mm-poster" style="{style}">{content}</div>')

    model = st.session_state.get("model_name", "ig_xrec")
    label = ds.MODEL_LABELS.get(model, "IG-XRec")
    st.markdown(
        f"""
        <div class="mm-hero mm-discover">
          <div class="mm-mosaic" aria-hidden="true">{''.join(covers)}</div>
          <div class="mm-intro">
            <div class="mm-eyebrow">MovieMind</div>
            <h1>发现你的下一部电影</h1>
            <p>选几种喜欢的类型，获取个性化片单，并看看每部电影为什么出现在推荐里。</p>
            <div class="mm-hero-meta">MovieLens 1M · {label}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    actions = st.columns([1, 1, 2])
    with actions[0]:
        st.page_link(st.session_state["_preferences_page"], label="设置观影偏好 →")
    with actions[1]:
        st.page_link(st.session_state["_rec_page"], label="查看个性化推荐 →")

    section("热门电影", "按训练集交互次数排序")
    if records:
        scroll_row(records)
    else:
        empty_state("暂无电影数据")

    stats = ds.dataset_stats()
    if stats:
        section("MovieLens 1M", "按用户交互时间划分训练集、验证集和测试集")
        stat_row([
            (f"{stats['n_users']:,}", "用户"),
            (f"{stats['n_items']:,}", "电影"),
            (f"{stats['n_train']:,}", "训练交互"),
            (f"{stats['density']*100:.2f}%", "交互密度"),
        ])
