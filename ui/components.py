"""可复用 UI 组件：电影卡片、指标卡、空状态。"""
from __future__ import annotations

import csv
import html
from functools import lru_cache
from urllib.parse import urlsplit

import streamlit as st

from services import data_service as ds

from .labels import genre_label, genre_list, localize_reason
from .theme import ACCENT, MUTED, poster_css


def _esc(x) -> str:
    return html.escape(str(x))


@lru_cache(maxsize=1)
def _poster_urls() -> dict[int, str]:
    source = ds.PROJECT_ROOT / "assets" / "posters.csv"
    movies = ds.items()
    if movies is None or not source.is_file():
        return {}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        urls = {}
        for row in csv.DictReader(handle):
            url = row["image"]
            parsed = urlsplit(url)
            if parsed.scheme == "https" and parsed.netloc == "m.media-amazon.com":
                urls[int(row["item_id"])] = url
    return {
        int(movie.item_idx): urls[int(movie.movie_id)]
        for movie in movies.itertuples()
        if int(movie.movie_id) in urls
    }


def poster_content(item_idx: int, title: str) -> tuple[str, str]:
    style, initials = poster_css(item_idx, title)
    url = _poster_urls().get(item_idx)
    artwork = (
        f"""<span class="mm-artwork" style="background-image:url('{_esc(url)}')" aria-hidden="true"></span>"""
        if url else ""
    )
    return style, f'<span class="mm-initials">{_esc(initials)}</span>{artwork}'


def movie_card(rec: dict, match_genres: list[str] | None = None) -> str:
    """生成单张电影卡片 HTML。

    rec 键：title, genres, year, score, rank_before, rank_after,
            reason, item_idx, (pop_train, is_tail 可选)
    """
    style, artwork = poster_content(rec["item_idx"], rec["title"])
    match = set(match_genres or [])
    chips = "".join(
        f'<span class="mm-chip{" match" if g in match else ""}">{_esc(genre_label(g))}</span>'
        for g in rec.get("genres", [])[:3]
    )
    year = rec.get("year")
    year_s = f"{year} · " if year else ""

    delta = rec.get("rank_after", 1) - rec.get("rank_before", 1) if "rank_before" in rec else 0
    if "rank_before" not in rec:
        delta_html = ""
    elif delta < 0:
        delta_html = f'<span class="mm-delta mm-up">↑{abs(delta)}</span>'
    elif delta > 0:
        delta_html = f'<span class="mm-delta mm-down">↓{delta}</span>'
    else:
        delta_html = '<span class="mm-delta mm-flat">–</span>'

    tail_badge = '<span class="mm-tail">长尾</span>' if rec.get("is_tail") else ""
    score = rec.get("score")
    score_html = f'<span class="mm-score">{score:.3f}</span>' if score is not None else ""
    reason = rec.get("reason", "")
    reason_html = f'<div class="mm-reason">{_esc(localize_reason(reason))}</div>' if reason else ""

    rank = rec.get("rank_after")
    rank_html = f'<span class="mm-rank">#{rank}</span>' if rank is not None else ""
    return f"""
    <div class="mm-card">
      <div class="mm-poster" style="{style}">
        {rank_html}
        {tail_badge}
        {artwork}
      </div>
      <div class="mm-body">
        <div class="mm-title">{_esc(rec["title"])}</div>
        <div class="mm-meta">{year_s}{_esc(genre_list(rec.get("genres", [])[:2]))}</div>
        <div class="mm-chips">{chips}</div>
        {f'<div class="mm-foot">{score_html}{delta_html}</div>' if score_html or delta_html else ""}
        {reason_html}
      </div>
    </div>
    """


def card_grid(recs: list[dict], cols: int = 5, match_genres: list[str] | None = None) -> None:
    if not recs:
        return
    for start in range(0, len(recs), cols):
        chunk = recs[start:start + cols]
        columns = st.columns(cols, gap="medium")
        for col, rec in zip(columns, chunk):
            with col:
                st.html(movie_card(rec, match_genres))
                if st.button("电影详情", key=f"detail_{rec['item_idx']}", use_container_width=True):
                    st.session_state["focus_item"] = rec["item_idx"]
                    st.switch_page(st.session_state["_detail_page"])


def scroll_row(recs: list[dict], match_genres: list[str] | None = None) -> None:
    """Netflix 式横向滚动行：一次渲染，靠 CSS overflow-x 滚动。"""
    if not recs:
        return
    cards = "".join(movie_card(r, match_genres) for r in recs)
    st.html(f'<div class="mm-row">{cards}</div>')


def metric_tiles(pairs: list[tuple[str, str]]) -> None:
    """纵向指标块；pairs = [(值, 标签), ...]"""
    cols = st.columns(len(pairs), gap="medium")
    for col, (value, label) in zip(cols, pairs):
        with col:
            st.markdown(
                f'<div class="mm-stat"><div class="v">{_esc(value)}</div>'
                f'<div class="k">{_esc(label)}</div></div>',
                unsafe_allow_html=True,
            )


def empty_state(title: str, hint: str = "") -> None:
    hint_html = f'<div style="font-size:13px;margin-top:8px;color:{MUTED}">{_esc(hint)}</div>' if hint else ""
    st.markdown(
        f"""
        <div style="padding:46px 30px;text-align:center;border-radius:18px;
             background:#0F141B;border:1px dashed #30363D;margin:12px 0">
          <div style="font-size:40px;margin-bottom:10px">🎞️</div>
          <div style="font-size:17px;font-weight:700;color:#F1F5F9">{_esc(title)}</div>
          {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def chip_line(genres: list[str], highlight: list[str] | None = None) -> str:
    hl = set(highlight or [])
    return "".join(
        f'<span class="mm-chip{" match" if g in hl else ""}">{_esc(genre_label(g))}</span>' for g in genres
    )
