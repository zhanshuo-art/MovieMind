"""UI 层数据访问：只读 meta/items/metrics/logs/checkpoints，不碰模型内部。

所有函数在文件缺失时返回 None 或空结构，由页面显示"训练中/暂无结果"。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed" / "ml1m"
RESULTS = PROJECT_ROOT / "results"
CKPT = PROJECT_ROOT / "checkpoints"
DEFAULT_TAG = "2024"

MODEL_LABELS = {
    "popularity": "热门度基线",
    "bpr_mf": "BPR-MF",
    "lightgcn": "LightGCN",
    "xsim_gcl": "XSimGCL",
    "ig_xrec": "IG-XRec",
}
MODEL_ORDER = ["popularity", "bpr_mf", "lightgcn", "xsim_gcl", "ig_xrec"]


def meta() -> dict:
    p = PROCESSED / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def items() -> pd.DataFrame | None:
    p = PROCESSED / "items.csv"
    if not p.exists():
        return None
    return _read_items(p, p.stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _read_items(p: Path, modified: int) -> pd.DataFrame:
    df = pd.read_csv(p, encoding="utf-8")
    df["genre_list"] = df["genres"].fillna("").apply(
        lambda s: [g for g in str(s).split("|") if g]
    )
    return df


def users() -> pd.DataFrame | None:
    p = PROCESSED / "users.csv"
    return pd.read_csv(p, encoding="utf-8") if p.exists() else None


def metrics() -> pd.DataFrame | None:
    p = RESULTS / "metrics.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, encoding="utf-8-sig")
    return df if len(df) else None


def intent_ablation() -> pd.DataFrame | None:
    path = RESULTS / "ablation_intent.csv"
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else None


def depth_ablation() -> pd.DataFrame | None:
    path = RESULTS / "ablation_depth.csv"
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else None


def trained_models(tag: str = DEFAULT_TAG) -> list[str]:
    if not CKPT.exists():
        return []
    found = []
    for p in CKPT.glob(f"*_{tag}.pt"):
        name = p.name[: -len(f"_{tag}.pt")]
        if name in MODEL_LABELS:
            found.append(name)
    return sorted(found, key=MODEL_ORDER.index)


def training_log(model: str, tag: str = DEFAULT_TAG) -> pd.DataFrame | None:
    p = RESULTS / "logs" / f"{model}_{tag}.jsonl"
    if not p.exists():
        return None
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows) if rows else None


def run_info(model: str, tag: str = DEFAULT_TAG) -> dict | None:
    p = RESULTS / "runs" / f"{model}_{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def dataset_stats() -> dict:
    m = meta()
    if not m:
        return {}
    return {
        "n_users": m.get("n_users"),
        "n_items": m.get("n_items"),
        "n_train": m.get("n_train"),
        "n_val": m.get("n_val"),
        "n_test": m.get("n_test"),
        "density": m.get("density"),
        "genres": m.get("genres", []),
        "rating_threshold": m.get("rating_threshold"),
        "split": m.get("split"),
    }


def popularity_distribution() -> pd.DataFrame | None:
    """训练集流行度分布（对数刻度分箱），供实验页展示热门 vs 长尾。"""
    it = items()
    if it is None:
        return None
    pop = it["pop_train"].to_numpy()
    bins = np.logspace(0, np.log1p(pop.max()) / np.log(10), 24)
    counts, edges = np.histogram(pop, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    thr = float(np.percentile(pop, 80))
    return pd.DataFrame({
        "pop": centers,
        "count": counts,
        "segment": ["长尾" if c <= thr else "热门" for c in centers],
        "threshold": thr,
    })


def metrics_ready() -> bool:
    return metrics() is not None
