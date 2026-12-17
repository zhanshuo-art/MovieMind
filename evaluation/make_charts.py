"""把 results/metrics.csv 与训练日志导出为报告用静态图（assets/result_charts/）。

只读已有结果，不重算任何指标。若无 metrics.csv 则直接退出并提示。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
OUT = PROJECT_ROOT / "assets" / "result_charts"

DARK = "#0D1117"
FG = "#F1F5F9"
MUTED = "#94A3B8"
GRID = "#21262D"
PRIMARY = "#8B5CF6"
ACCENT = "#22D3EE"

LABELS = {"popularity": "Popularity", "bpr_mf": "BPR-MF", "lightgcn": "LightGCN",
          "xsim_gcl": "XSimGCL", "ig_xrec": "IG-XRec"}
COLORS = {"Popularity": MUTED, "BPR-MF": "#F59E0B", "LightGCN": "#22D3EE",
          "XSimGCL": "#8B5CF6", "IG-XRec": "#F472B6"}


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_facecolor(DARK)
    ax.set_title(title, color=FG, fontsize=12, pad=12)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def chart_model_metrics(df: pd.DataFrame) -> Path | None:
    base = df[df["variant"] == "base"].copy()
    if base.empty:
        return None
    base["label"] = base["model"].map(lambda m: LABELS.get(m, m))
    metrics = [("test_recall@20", "Recall@20"), ("test_ndcg@20", "NDCG@20"),
               ("test_tail_coverage@20", "Tail Coverage@20")]
    metrics = [(m, t) for m, t in metrics if m in base.columns]

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.2), facecolor=DARK)
    if len(metrics) == 1:
        axes = [axes]
    for ax, (col, title) in zip(axes, metrics):
        labels = base["label"].tolist()
        vals = base[col].to_numpy(dtype=float)
        colors = [COLORS.get(lbl, PRIMARY) for lbl in labels]
        bars = ax.bar(labels, vals, color=colors, width=0.62)
        _style(ax, title)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                    ha="center", va="bottom", color=FG, fontsize=8.5)
        ax.margins(y=0.18)
    fig.tight_layout()
    path = OUT / "model_comparison.png"
    fig.savefig(path, dpi=170, facecolor=DARK)
    plt.close(fig)
    return path


def chart_tradeoff(df: pd.DataFrame) -> Path | None:
    sub = df[(df["variant"] == "rerank") & df["alpha"].notna()]
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.6), facecolor=DARK)
    for model, g in sub.groupby("model"):
        g = g.sort_values("alpha")
        name = LABELS.get(model.replace("+rerank", ""), model)
        ax.plot(g["test_recall@20"], g["test_tail_coverage@20"], marker="o",
                label=name, color=COLORS.get(name, PRIMARY), linewidth=2)
        for _, row in g.iterrows():
            ax.annotate(f"α={row['alpha']:g}",
                        (row["test_recall@20"], row["test_tail_coverage@20"]),
                        textcoords="offset points", xytext=(0, 8),
                        fontsize=7.5, color=MUTED, ha="center")
    _style(ax, "准确率—长尾覆盖权衡（α 网格，测试集）", "Tail Coverage@20")
    ax.set_xlabel("Recall@20", color=MUTED, fontsize=10)
    leg = ax.legend(facecolor=DARK, edgecolor=GRID, labelcolor=FG, fontsize=9)
    fig.tight_layout()
    path = OUT / "accuracy_tail_tradeoff.png"
    fig.savefig(path, dpi=170, facecolor=DARK)
    plt.close(fig)
    return path


def chart_training_curves(tag: str = "2024") -> Path | None:
    logs = {}
    for p in sorted((RESULTS / "logs").glob(f"*_{tag}.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows:
            logs[p.name[: -len(f"_{tag}.jsonl")]] = pd.DataFrame(rows)
    if not logs:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=DARK)
    for name, log in logs.items():
        label = LABELS.get(name, name)
        color = COLORS.get(label, PRIMARY)
        axes[0].plot(log["epoch"], log["train_loss"], label=label, color=color, linewidth=1.8)
        axes[1].plot(log["epoch"], log["val_ndcg@20"], label=label, color=color, linewidth=1.8)
    _style(axes[0], "训练损失", "BPR loss")
    _style(axes[1], "验证 NDCG@20", "NDCG@20")
    axes[0].set_xlabel("epoch", color=MUTED, fontsize=10)
    axes[1].set_xlabel("epoch", color=MUTED, fontsize=10)
    axes[1].legend(facecolor=DARK, edgecolor=GRID, labelcolor=FG, fontsize=9)
    fig.tight_layout()
    path = OUT / "training_curves.png"
    fig.savefig(path, dpi=170, facecolor=DARK)
    plt.close(fig)
    return path


def chart_popularity(processed: Path | None = None) -> Path | None:
    processed = processed or (PROJECT_ROOT / "data" / "processed" / "ml1m")
    items = processed / "items.csv"
    if not items.exists():
        return None
    pop = pd.read_csv(items, encoding="utf-8")["pop_train"].to_numpy()
    thr = float(np.percentile(pop, 80))
    fig, ax = plt.subplots(figsize=(6.8, 4.2), facecolor=DARK)
    ax.hist(pop, bins=np.logspace(0, np.log10(pop.max() + 1), 40), color=PRIMARY, alpha=0.9)
    ax.axvline(thr, color="#F59E0B", linestyle="--", linewidth=1.6, label=f"P80 = {thr:.0f}")
    ax.set_xscale("log")
    _style(ax, "训练集电影流行度分布（对数横轴）", "电影数量")
    ax.set_xlabel("训练集交互次数", color=MUTED, fontsize=10)
    ax.legend(facecolor=DARK, edgecolor=GRID, labelcolor=FG, fontsize=9)
    fig.tight_layout()
    path = OUT / "popularity_distribution.png"
    fig.savefig(path, dpi=170, facecolor=DARK)
    plt.close(fig)
    return path


def main(tag: str = "2024") -> None:
    installed = set(font_manager.get_font_names())
    for family in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimHei"):
        if family in installed:
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    metrics_csv = RESULTS / "metrics.csv"
    if metrics_csv.exists():
        df = pd.read_csv(metrics_csv, encoding="utf-8-sig")
        made += [p for p in (chart_model_metrics(df), chart_tradeoff(df)) if p]
    else:
        print("缺少 results/metrics.csv，跳过模型指标图")
    p = chart_training_curves(tag)
    if p:
        made.append(p)
    p = chart_popularity()
    if p:
        made.append(p)
    for p in made:
        print("saved", p.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "2024")
