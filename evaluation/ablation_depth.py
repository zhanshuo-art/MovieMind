"""Full IG-XRec depth comparison on the official MovieMind split."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

from training.data import PROJECT_ROOT
from training.train import load_config, train_one

SEED = 2024
BUDGET = 40
DEPTHS = (2, 1, 3)
RESULTS = PROJECT_ROOT / "results"


def completed_run(tag: str, config: dict) -> dict | None:
    run = RESULTS / "runs" / f"ig_xrec_{tag}.json"
    checkpoint = PROJECT_ROOT / "checkpoints" / f"ig_xrec_{tag}.pt"
    if not run.is_file() or not checkpoint.is_file():
        return None
    result = json.loads(run.read_text(encoding="utf-8"))
    if result["seed"] != SEED or result["config"] != config:
        raise ValueError(f"Existing {tag} uses a different configuration")
    if not (result["epochs_run"] == BUDGET or
            (result["early_stopped"] and result["epochs_run"] < BUDGET)):
        raise ValueError(f"Existing {tag} has an incompatible run length")
    return result


def write_rows(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows).sort_values("layers")
    temporary = RESULTS / "ablation_depth.tmp"
    temporary.write_text(table.to_csv(index=False), encoding="utf-8-sig")
    temporary.replace(RESULTS / "ablation_depth.csv")
    return table


def describe(table: pd.DataFrame) -> None:
    best = table.loc[table["val_ndcg@20"].idxmax()]
    rows = [
        "# IG-XRec 图传播深度消融",
        "",
        "按验证集 NDCG@20 比较传播深度。每组 seed 2024、64 维、最多 40 轮，早停耐心 10。"
        "类型对齐、对比学习和数据划分保持一致。测试指标是基础排序，耗时受系统负载影响。",
        "",
        "| 层数 | 最佳轮 / 实际轮 | 验证 NDCG@20 | 测试 Recall@20 | 测试 NDCG@20 | 测试长尾覆盖@20 | CPU 分钟 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.to_dict("records"):
        rows.append(
            f"| {row['layers']} | {row['best_epoch']} / {row['epochs_run']} | "
            f"{row['val_ndcg@20']:.6f} | {row['test_recall@20']:.2%} | "
            f"{row['test_ndcg@20']:.6f} | {row['test_tail_coverage@20']:.2%} | "
            f"{row['train_time_sec']/60:.1f} |"
        )
    rows.extend([
        "",
        f"本次验证 NDCG@20 最高的是 {int(best['layers'])} 层（{best['val_ndcg@20']:.6f}）。"
        "本实验仅使用一个随机种子，尚不足以确认差值的跨种子稳定性。",
    ])
    (RESULTS / "ablation_depth.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    base = load_config()
    rows = []
    for depth in DEPTHS:
        config = copy.deepcopy(base)
        config["model"]["n_layers"] = depth
        tag = "2024" if depth == 2 else f"abl_depth{depth}_{SEED}"
        result = completed_run(tag, config)
        if result is None:
            if depth == 2:
                raise FileNotFoundError("The official two-layer reference run is required")
            result = train_one("ig_xrec", config, BUDGET, SEED, tag, config["data"]["processed_dir"])
        else:
            print(f"Reusing {tag} with {depth} graph layers")
        rows.append({
            "layers": depth, "seed": SEED, "max_epochs": BUDGET, "tag": tag,
            "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
            "early_stopped": result["early_stopped"],
            "val_recall@20": result["val"]["recall@20"],
            "val_ndcg@20": result["val"]["ndcg@20"],
            "test_recall@20": result["test"]["recall@20"],
            "test_ndcg@20": result["test"]["ndcg@20"],
            "test_tail_coverage@20": result["test"]["tail_coverage@20"],
            "train_time_sec": result["train_time_sec"],
        })
        table = write_rows(rows)
    describe(table)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
