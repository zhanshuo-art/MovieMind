"""消融实验驱动。

两类：
1. 结构消融：IG-XRec 去掉类型兴趣分支（λ_intent=0）、以及 λ_intent 敏感性网格。
2. 重排序 α 网格：汇总 results/metrics.csv 中 variant==rerank 的行，输出准确率—长尾权衡表。

注意：λ_intent=0 的 IG-XRec 在结构上等价于 XSimGCL（同一图编码 + 同一对比分支），
这一点会在结果中如实说明，而不是当成独立模型。
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from training.data import PROJECT_ROOT
from training.train import load_config, train_one


def run_intent_ablation(
    lambdas: tuple[float, ...] = (0.0, 0.01, 0.05, 0.2),
    seed: int = 2024,
    epochs: int | None = None,
    data_dir: str = "data/processed/ml1m",
) -> pd.DataFrame:
    base_cfg = load_config()
    rows = []
    out = PROJECT_ROOT / "results" / "ablation_intent.csv"
    for lam in lambdas:
        cfg = copy.deepcopy(base_cfg)
        cfg["model"]["lambda_intent"] = lam
        tag = f"abl_intent{lam:g}_{seed}"
        budget = epochs if epochs is not None else cfg["model"]["epochs"]
        res = None
        for candidate in (tag, str(seed)):
            stem = f"ig_xrec_{candidate}"
            run = PROJECT_ROOT / "results" / "runs" / f"{stem}.json"
            checkpoint = PROJECT_ROOT / "checkpoints" / f"{stem}.pt"
            if not (run.is_file() and checkpoint.is_file()):
                continue
            existing = json.loads(run.read_text(encoding="utf-8"))
            if (
                existing["config"] == cfg
                and cfg["data"]["processed_dir"] == data_dir
                and existing["seed"] == seed
                and (existing["epochs_run"] == budget or
                     (existing["early_stopped"] and existing["epochs_run"] < budget))
            ):
                res = existing
                tag = candidate
                break
        if res is None:
            res = train_one("ig_xrec", cfg, epochs, seed, tag, data_dir)
        rows.append({
            "ablation": "lambda_intent",
            "setting": lam,
            "seed": seed,
            "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"],
            "tag": tag,
            "val_ndcg@20": res["val"]["ndcg@20"],
            "test_recall@20": res["test"]["recall@20"],
            "test_ndcg@20": res["test"]["ndcg@20"],
            "test_tail_coverage@20": res["test"]["tail_coverage@20"],
            "train_time_sec": res["train_time_sec"],
        })
        pd.DataFrame(rows).sort_values("setting").to_csv(out, index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows).sort_values("setting")
    print(df.to_string(index=False))
    return df


def summarize_alpha_grid(metrics_csv: str | Path = "results/metrics.csv") -> pd.DataFrame:
    path = Path(metrics_csv)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    df = pd.read_csv(path, encoding="utf-8-sig")
    sub = df[df["variant"] == "rerank"][[
        "model", "alpha", "candidate_limit", "test_recall@20", "test_ndcg@20",
        "test_tail_coverage@20", "test_avg_popularity@20",
    ]]
    out = PROJECT_ROOT / "results" / "ablation_alpha.csv"
    sub.to_csv(out, index=False, encoding="utf-8-sig")
    print(sub.to_string(index=False))
    return sub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["intent", "alpha"], default="alpha")
    ap.add_argument("--lambdas", default="0.0,0.01,0.05,0.2")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    if args.kind == "intent":
        run_intent_ablation(tuple(float(x) for x in args.lambdas.split(",")), epochs=args.epochs)
    else:
        summarize_alpha_grid()
