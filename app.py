"""MovieMind · Streamlit 主入口。

启动：
    cd MovieMind
    D:/anaconda/python.exe -m streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services import data_service as ds  # noqa: E402
from ui.labels import genre_list  # noqa: E402
from ui.state import init_state, reset  # noqa: E402
from ui.theme import inject_css  # noqa: E402
from ui.views import detail, explain, experiments, home, preferences, recommend  # noqa: E402

st.set_page_config(
    page_title="MovieMind · 个性化电影推荐",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="auto",
)
inject_css()
init_state()

# ---------- 侧边栏 ----------
with st.sidebar:
    st.markdown(
        '<div style="padding:6px 0 14px">'
        '<div style="font-size:22px;font-weight:800;letter-spacing:-0.02em">'
        '🎬 MovieMind</div>'
        '<div style="font-size:11.5px;color:#94A3B8;margin-top:4px">'
        '图对比学习 · 个性化电影推荐</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    trained = ds.trained_models()
    user_idx = st.session_state.get("user_idx")
    st.markdown(
        f'<div style="font-size:11.5px;color:#94A3B8;line-height:1.9;'
        f'padding:10px 12px;border-radius:10px;background:#12171F;border:1px solid #21262D">'
        f'身份：<b style="color:#F1F5F9">'
        f'{"冷启动" if user_idx is None else f"用户 {user_idx}"}</b><br>'
        f'偏好：<b style="color:#F1F5F9">'
        f'{genre_list(st.session_state.get("genre_prefs", [])) or "未设置"}</b><br>'
        f'已训练权重：<b style="color:#F1F5F9">'
        f'{len(trained)} 个</b>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if st.button("重置全部设置", use_container_width=True):
        reset()
        st.rerun()

    st.markdown(
        '<div style="font-size:11px;color:#64748B;margin-top:18px;line-height:1.8">'
        "数据：MovieLens 1M（评分 ≥ 4 视为正向交互）<br>"
        "划分：每位用户按时间保留最近两次正向交互供验证和测试<br>"
        "指标均来自本地真实运行</div>",
        unsafe_allow_html=True,
    )

# ---------- 导航 ----------
rec_page = st.Page(recommend.render, title="个性化推荐", icon="✨", url_path="recommend")
st.session_state["_rec_page"] = rec_page
explain_page = st.Page(explain.render, title="推荐解释", icon="🔍", url_path="explain")
st.session_state["_explain_page"] = explain_page
detail_page = st.Page(detail.render, title="电影详情", icon="🎞️", url_path="detail")

preferences_page = st.Page(preferences.render, title="偏好设置", icon="🎛️", url_path="preferences")
st.session_state["_preferences_page"] = preferences_page

st.session_state["_detail_page"] = detail_page

nav = st.navigation({
    "发现": [
        st.Page(home.render, title="首页", icon="🏠", url_path="home", default=True),
        preferences_page,
        rec_page,
        detail_page,
        explain_page,
    ],
    "实验": [
        st.Page(experiments.render, title="实验展示", icon="📊", url_path="experiments"),
    ],
})

nav.run()
