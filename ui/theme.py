"""全局视觉主题：深色影院感 × 学术可视化。

色板（项目约定）：
    bg #0D1117 / surface #161B22 / primary #8B5CF6
    accent #22D3EE / text #F1F5F9 / muted #94A3B8

视觉参考：Netflix 的横向内容行与大 banner、Disney+ 的圆角海报网格与充足留白、
Letterboxd 的信息密度与小字号层级、Spotify 的分组侧栏与选中态。
海报统一 2:3 比例；所有动效只用 transform/box-shadow，避免布局抖动。
"""
from __future__ import annotations

import hashlib

import streamlit as st

BG = "#0D1117"
SURFACE = "#161B22"
ELEVATED = "#1B222C"
PRIMARY = "#8B5CF6"
ACCENT = "#22D3EE"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
BORDER = "#21262D"

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, size=13),
    title=dict(font=dict(size=15, color=TEXT)),
    margin=dict(l=48, r=20, t=48, b=40),
    xaxis=dict(gridcolor="#21262D", zerolinecolor="#21262D", linecolor="#30363D"),
    yaxis=dict(gridcolor="#21262D", zerolinecolor="#21262D", linecolor="#30363D"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
    hoverlabel=dict(bgcolor=SURFACE, font_size=12, font_color=TEXT),
)

MODEL_COLORS = {
    "热门度基线": MUTED,
    "BPR-MF": "#F59E0B",
    "LightGCN": "#22D3EE",
    "XSimGCL": "#8B5CF6",
    "IG-XRec": "#F472B6",
}


def plotly_layout(**overrides) -> dict:
    """合并基础布局与覆盖项；嵌套 dict 递归合并，避免重复关键字。

    plotly 不接受同时传 `title` 两次，也不能混用 `xaxis` 与 `xaxis_title`，
    因此统一走本函数，覆盖项里请用 `xaxis=dict(title=...)` 形式。
    """
    base = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PLOTLY_LAYOUT.items()}
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', 'Segoe UI', 'Microsoft YaHei', system-ui, sans-serif;
            -webkit-font-smoothing: antialiased;
        }}
        .stApp {{
            background:
              radial-gradient(1200px 600px at 12% -10%, rgba(139,92,246,0.16), transparent 60%),
              radial-gradient(900px 500px at 88% 0%, rgba(34,211,238,0.10), transparent 55%),
              {BG};
        }}
        .block-container {{ padding-top: 2.2rem; max-width: 1500px; }}

        /* ---------------- 侧栏 ---------------- */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #10151d 0%, {BG} 100%);
            border-right: 1px solid {BORDER};
        }}
        section[data-testid="stSidebar"] * {{ color: {TEXT}; }}
        /* 分组标题 */
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            font-size: 10.5px !important; letter-spacing: .18em; text-transform: uppercase;
            color: #64748B !important; font-weight: 700; margin: 14px 0 4px;
        }}
        /* 导航项 + 选中态高亮 */
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"],
        section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] ~ div a {{
            border-radius: 9px; padding: 7px 10px !important; margin: 2px 0;
            border-left: 3px solid transparent;
            transition: background .16s ease, border-color .16s ease, transform .16s ease;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{
            background: rgba(139,92,246,0.10); transform: translateX(2px);
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {{
            background: linear-gradient(90deg, rgba(139,92,246,0.30), rgba(139,92,246,0.04));
            border-left-color: {PRIMARY};
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] span {{
            color: #FFFFFF !important; font-weight: 650;
        }}
        header[data-testid="stHeader"] {{ background: transparent; }}

        /* ---------------- 排版三级 ---------------- */
        h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.022em; }}
        p, span, label, li {{ color: {TEXT}; }}
        .mm-muted {{ color: {MUTED}; }}
        .mm-label {{
            font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase;
            color: {MUTED}; font-weight: 600;
        }}
        .mm-display {{ font-size: 46px; font-weight: 800; line-height: 1.04; letter-spacing: -0.035em; }}
        .mm-h2 {{ font-size: 22px; font-weight: 750; letter-spacing: -0.02em; }}
        .mm-body {{ font-size: 13.5px; line-height: 1.7; color: #CBD5E1; }}

        /* ---------------- Hero ---------------- */
        .mm-hero {{
            position: relative; padding: 54px 44px 44px; border-radius: 24px; overflow: hidden;
            background:
              radial-gradient(720px 340px at 12% 0%, rgba(139,92,246,0.34), transparent 70%),
              radial-gradient(620px 320px at 94% 26%, rgba(34,211,238,0.18), transparent 70%),
              linear-gradient(160deg, #1A2130 0%, #0E1219 100%);
            border: 1px solid #2A3140;
            box-shadow: 0 26px 70px rgba(0,0,0,0.5);
            margin-bottom: 26px;
        }}
        .mm-hero h1 {{
            font-size: 54px; font-weight: 800; margin: 12px 0 12px; letter-spacing: -0.04em;
            background: linear-gradient(96deg, #FFFFFF 8%, {PRIMARY} 58%, {ACCENT} 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }}
        .mm-hero p {{ color: #B6C2D2; font-size: 15.5px; max-width: 680px; line-height: 1.72; }}

        /* ---------------- 统计条 ---------------- */
        .mm-stat-row {{ display:flex; gap:14px; flex-wrap:wrap; margin: 6px 0 22px; }}
        .mm-stat {{
            flex:1 1 150px; padding: 16px 18px; border-radius: 14px;
            background: {SURFACE}; border: 1px solid {BORDER};
            border-top: 2px solid rgba(139,92,246,0.55);
            transition: transform .18s ease, border-color .18s ease;
        }}
        .mm-stat:hover {{ transform: translateY(-2px); border-color: rgba(139,92,246,0.5); }}
        .mm-stat .v {{ font-size: 26px; font-weight: 800; color: {TEXT}; line-height: 1.1;
                       font-variant-numeric: tabular-nums; }}
        .mm-stat .k {{ font-size: 11px; color: {MUTED}; margin-top: 6px; letter-spacing: .07em;
                       text-transform: uppercase; }}

        /* ---------------- 横向内容行（Netflix 式） ---------------- */
        .mm-row {{
            display: flex; gap: 15px; overflow-x: auto; overflow-y: visible;
            padding: 8px 2px 22px; scroll-snap-type: x proximity;
            scrollbar-width: thin; scrollbar-color: #2A3140 transparent;
        }}
        .mm-row::-webkit-scrollbar {{ height: 7px; }}
        .mm-row::-webkit-scrollbar-track {{ background: transparent; }}
        .mm-row::-webkit-scrollbar-thumb {{ background: #2A3140; border-radius: 99px; }}
        .mm-row::-webkit-scrollbar-thumb:hover {{ background: {PRIMARY}; }}
        .mm-row > .mm-card {{ flex: 0 0 172px; scroll-snap-align: start; }}

        /* ---------------- 电影卡片 ---------------- */
        .mm-card {{
            background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px;
            overflow: hidden; height: 100%; display:flex; flex-direction: column;
            transition: transform .2s cubic-bezier(.2,.7,.3,1),
                        border-color .2s ease, box-shadow .2s ease;
            will-change: transform;
        }}
        .mm-card:hover {{
            transform: translateY(-6px) scale(1.022);
            border-color: rgba(139,92,246,0.65);
            box-shadow: 0 22px 48px rgba(0,0,0,0.62), 0 0 0 1px rgba(139,92,246,0.25);
            z-index: 5;
        }}
        /* 2:3 海报比例 */
        .mm-poster {{
            position: relative; width: 100%; aspect-ratio: 2 / 3;
            display:flex; align-items:center; justify-content:center;
            font-size: 40px; font-weight: 800; color: rgba(255,255,255,0.9);
            letter-spacing: .06em; text-shadow: 0 2px 14px rgba(0,0,0,0.55);
            overflow: hidden;
        }}
        .mm-poster::after {{
            content: ""; position: absolute; inset: 0;
            background: linear-gradient(to top, rgba(13,17,23,0.72) 0%, transparent 46%);
            opacity: .9; transition: opacity .2s ease;
        }}
        .mm-card:hover .mm-poster::after {{ opacity: .55; }}
        .mm-rank {{
            position:absolute; top:9px; left:9px; z-index:2;
            font-size: 11px; font-weight: 700; font-variant-numeric: tabular-nums;
            padding: 3px 8px; border-radius: 999px;
            background: rgba(13,17,23,0.8); color: {TEXT}; border: 1px solid rgba(255,255,255,0.16);
            backdrop-filter: blur(6px);
        }}
        .mm-tail {{
            position:absolute; top:9px; right:9px; z-index:2;
            font-size: 10px; font-weight: 650; padding: 3px 8px; border-radius: 999px;
            background: rgba(34,211,238,0.18); color: {ACCENT}; border: 1px solid rgba(34,211,238,0.45);
            backdrop-filter: blur(6px);
        }}
        .mm-body {{ padding: 12px 13px 14px; display:flex; flex-direction:column; gap:6px; flex:1; }}
        .mm-title {{
            font-size: 13.5px; font-weight: 650; color: {TEXT}; line-height: 1.32;
            display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;
            min-height: 2.6em; transition: color .18s ease;
        }}
        .mm-card:hover .mm-title {{ color: #FFFFFF; }}
        .mm-meta {{ font-size: 10.5px; color: {MUTED}; letter-spacing: .02em; }}
        .mm-chips {{ display:flex; flex-wrap:wrap; gap:4px; }}
        .mm-chip {{
            font-size: 9.5px; padding: 2px 7px; border-radius: 5px; font-weight: 550;
            background: rgba(139,92,246,0.13); color: #C4B5FD; border: 1px solid rgba(139,92,246,0.26);
        }}
        .mm-chip.match {{
            background: rgba(34,211,238,0.13); color: {ACCENT}; border-color: rgba(34,211,238,0.42);
        }}
        .mm-foot {{ display:flex; align-items:center; justify-content:space-between; margin-top:auto;
                    padding-top: 4px; }}
        .mm-score {{ font-size: 12.5px; font-weight: 700; color: {PRIMARY};
                     font-variant-numeric: tabular-nums; }}
        .mm-delta {{ font-size: 10px; font-weight: 650; padding: 1px 6px; border-radius: 5px; }}
        .mm-up {{ color: {ACCENT}; background: rgba(34,211,238,0.12); }}
        .mm-down {{ color: #F59E0B; background: rgba(245,158,11,0.12); }}
        .mm-flat {{ color: {MUTED}; background: rgba(148,163,184,0.12); }}
        .mm-reason {{ font-size: 10px; color: {MUTED}; line-height: 1.5;
                      display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }}

        /* ---------------- 区块标题 ---------------- */
        .mm-section {{
            display:flex; align-items:baseline; gap:12px; margin: 34px 0 10px;
            border-left: 3px solid {PRIMARY}; padding-left: 12px;
        }}
        .mm-section h3 {{ margin:0; font-size: 19px; font-weight: 720; letter-spacing: -0.015em; }}
        .mm-section span {{ font-size: 12px; color: {MUTED}; }}

        /* ---------------- 提示条 ---------------- */
        .mm-note {{
            padding: 12px 16px; border-radius: 12px; font-size: 13px; line-height: 1.65;
            background: rgba(34,211,238,0.07); border: 1px solid rgba(34,211,238,0.22);
            color: #A5F3FC;
        }}
        .mm-warn {{
            padding: 12px 16px; border-radius: 12px; font-size: 13px; line-height: 1.65;
            background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.28);
            color: #FCD34D;
        }}

        /* ---------------- 控件 ---------------- */
        div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {{
            background: {SURFACE} !important; border-color: {BORDER} !important;
            border-radius: 10px !important;
        }}
        .stButton > button {{
            border-radius: 10px; border: 1px solid rgba(139,92,246,0.45);
            background: linear-gradient(180deg, rgba(139,92,246,0.22), rgba(139,92,246,0.12));
            color: {TEXT}; font-weight: 600; transition: all .18s ease;
        }}
        .stButton > button:hover {{
            border-color: {PRIMARY}; background: rgba(139,92,246,0.32); transform: translateY(-1px);
        }}
        div[data-testid="stMetricValue"] {{ color: {TEXT}; font-variant-numeric: tabular-nums; }}
        .stDataFrame {{ border-radius: 12px; overflow: hidden; }}
        div[data-testid="stTabs"] button[role="tab"] {{ border-radius: 8px 8px 0 0; }}
        
        .mm-poster .mm-artwork {{
            position:absolute; inset:0; background-size:cover; background-position:center;
        }}
        .mm-poster .mm-rank, .mm-poster .mm-tail {{ z-index:2; }}
        .mm-poster .mm-initials {{ opacity:.7; }}
        .mm-card:hover .mm-artwork {{ transform:scale(1.04); }}
        .mm-artwork {{ transition:transform .25s ease; }}
        .mm-hero.mm-discover {{
            position:relative; isolation:isolate; overflow:hidden; min-height:310px;
            display:flex; align-items:center; margin-bottom:4px; padding:clamp(22px, 5vw, 60px);
            background:#151319; border:1px solid #433330;
        }}
        .mm-discover::after {{
            content:""; position:absolute; inset:0; z-index:-1;
            background:linear-gradient(90deg,#141116 10%,#141116f5 31%,#141116a8 54%,#14111624 100%);
        }}
        .mm-intro {{ max-width:510px; }}
        .mm-hero.mm-discover h1 {{
            color:#fff4e8; -webkit-text-fill-color:#fff4e8; background:none;
            font-size:clamp(32px, 5vw, 65px); letter-spacing:-.055em; line-height:1.12;
        }}
        .mm-discover .mm-eyebrow, .mm-hero-meta {{ color:#f3b781; }}
        .mm-hero-meta {{ margin-top:18px; font-size:13px; }}
        .mm-mosaic {{
            position:absolute; right:-4%; top:-30%; width:62%; height:165%; z-index:-2;
            display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px;
            align-content:center; transform:rotate(-9deg); opacity:.92;
        }}
        .mm-mosaic .mm-poster {{ border-radius:8px; }}
        @media(max-width:700px) {{
            .mm-mosaic {{ width:95%; opacity:.56; right:-32%; }}
            .mm-discover::after {{ background:linear-gradient(90deg,#141116 8%,#141116e8 43%,#14111640); }}
        }}
</style>
        """,
        unsafe_allow_html=True,
    )


def _hue(seed: int) -> float:
    h = int(hashlib.md5(str(seed).encode()).hexdigest()[:8], 16)
    return (h % 360) / 360.0


def poster_css(item_idx: int, title: str) -> tuple[str, str]:
    """无海报图，用确定性渐变色块 + 首字母代替，视觉上区分且不伪造素材。"""
    h = _hue(item_idx)
    h2 = (h + 0.13) % 1.0
    c1 = f"hsl({int(h*360)}, 64%, 36%)"
    c2 = f"hsl({int(h2*360)}, 58%, 14%)"
    initials = "".join(w[0] for w in str(title).replace("(", "").split()[:2]).upper() or "MM"
    return f"background: linear-gradient(150deg, {c1} 0%, {c2} 100%);", initials


def section(title: str, subtitle: str = "") -> None:
    sub = f"<span>{subtitle}</span>" if subtitle else ""
    st.markdown(f'<div class="mm-section"><h3>{title}</h3>{sub}</div>', unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    cls = "mm-warn" if warn else "mm-note"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def stat_row(pairs: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="mm-stat"><div class="v">{v}</div><div class="k">{k}</div></div>'
        for v, k in pairs
    )
    st.markdown(f'<div class="mm-stat-row">{cells}</div>', unsafe_allow_html=True)
