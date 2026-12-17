"""电影详情：元数据 + 与用户偏好的类型匹配情况。"""
from __future__ import annotations

from html import escape

import streamlit as st

from services import data_service as ds
from ui.labels import genre_label, genre_list
from ui.model_cache import load_service
from ui.components import empty_state, poster_content
from ui.theme import ACCENT, MUTED, PRIMARY, section


def render() -> None:
    st.markdown("### 电影详情")
    items = ds.items()
    if items is None:
        empty_state("暂无电影数据")
        return

    trained = ds.trained_models()
    model_name = st.session_state.get("model_name", "ig_xrec")
    if model_name not in trained:
        model_name = trained[-1] if trained else None
    if model_name is None:
        empty_state("模型训练中 / 暂无权重", "详情页需要模型提供流行度与分数信息")
        return

    try:
        service = load_service(model_name)
    except Exception as exc:
        empty_state("模型载入失败", f"{type(exc).__name__}: {exc}")
        return

    # ---------- 选择电影 ----------
    focus = st.session_state.get("focus_item")
    title_map = {f"{r.title} ({int(r.item_idx)})": int(r.item_idx) for r in items.itertuples()}
    labels = sorted(title_map)
    default_idx = 0
    if focus is not None:
        for k, lbl in enumerate(labels):
            if title_map[lbl] == focus:
                default_idx = k
                break

    pick = st.selectbox("选择电影", labels, index=default_idx)
    item_idx = title_map[pick]
    st.session_state["focus_item"] = item_idx

    try:
        detail = service.item_detail(item_idx)
        exp = service.explain(st.session_state.get("user_idx"), item_idx,
                              st.session_state.get("genre_prefs"))
    except Exception as exc:
        empty_state("读取失败", f"{type(exc).__name__}: {exc}")
        return

    # ---------- 头部 ----------
    style, artwork = poster_content(item_idx, detail["title"])
    match = set(exp["matched_genres"])
    chips = "".join(
        f'<span class="mm-chip{" match" if g in match else ""}">{escape(genre_label(g))}</span>'
        for g in detail["genres"]
    )
    st.markdown(
        f"""
        <div style="display:flex;gap:26px;align-items:stretch;margin:10px 0 8px;flex-wrap:wrap">
          <div class="mm-poster" style="{style}width:190px;aspect-ratio:2/3;border-radius:16px;
               flex:0 0 auto">{artwork}</div>
          <div style="flex:1 1 320px;min-width:280px">
            <div style="font-size:30px;font-weight:800;line-height:1.2">{escape(detail['title'])}</div>
            <div style="font-size:13px;color:{MUTED};margin:10px 0 12px">
              {detail.get('year') or '—'} · 电影编号 {detail.get('movie_id')} ·
              训练集交互 {detail['pop_train']:,} 次（流行度排名 #{detail['pop_rank']}）
            </div>
            <div class="mm-chips">{chips}</div>
            <div style="margin-top:14px;font-size:13px;color:{MUTED}">
              {"<span class='mm-chip' style='border-color:rgba(34,211,238,.4);color:" + ACCENT + "'>长尾电影</span>"
               if detail['is_tail'] else
               "<span class='mm-chip'>热门电影</span>"}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- 匹配度 ----------
    section("与你偏好的匹配情况", "基于电影类型与你选择的偏好 / 历史类型分布")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.metric("类型匹配比例", f"{exp['match_ratio']*100:.0f}%")
    with c2:
        st.metric("匹配的类型数", f"{len(exp['matched_genres'])} / {len(exp['item_genres'])}")
    with c3:
        score = exp["model_score"]
        st.metric("模型分数", "—" if score is None else f"{score:.3f}")

    if exp["user_top_genres"]:
        st.markdown(
            f'<div style="font-size:13px;color:{MUTED};margin-top:6px">'
            f'你的主要偏好类型：<b style="color:{PRIMARY}">'
            f'{genre_list(exp["user_top_genres"])}</b></div>',
            unsafe_allow_html=True,
        )
    if exp["matched_genres"]:
        st.markdown(
            f'<div class="mm-note" style="margin-top:10px">这部电影与你偏好的 '
            f'<b>{genre_list(exp["matched_genres"])}</b> 类型重合。</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="mm-warn" style="margin-top:10px">'
            "这部电影的类型与你当前的偏好没有重合，属于探索性推荐。</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div style="font-size:12px;color:{MUTED};margin-top:14px">{exp["score_note"]}</div>',
        unsafe_allow_html=True,
    )

    if st.button("查看推荐解释 →", key="to_explain"):
        st.switch_page(st.session_state.get("_explain_page", "app.py"))
