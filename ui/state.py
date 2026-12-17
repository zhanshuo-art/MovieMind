"""会话状态：用户身份、偏好类型、已看列表、模型与排序设置。

控件使用页面专用的临时 key，on_change 将修改写入跨页业务状态。
"""
from __future__ import annotations

import streamlit as st

DEFAULTS = {
    # 业务状态
    "user_idx": None,          # None 表示冷启动
    "genre_prefs": [],
    "seen_items": [],
    "model_name": "ig_xrec",
    "top_k": 10,
    "tail_mode": False,
    "rerank_alpha": 0.1,
    "focus_item": None,        # 详情/解释页当前电影
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def bind_widget(key: str, field: str, value=None, convert=None) -> dict:
    """Use a temporary page widget key with a shared, persistent value."""
    st.session_state[key] = st.session_state[field] if value is None else value

    def commit():
        value = st.session_state[key]
        st.session_state[field] = convert(value) if convert else value

    return {"key": key, "on_change": commit}
