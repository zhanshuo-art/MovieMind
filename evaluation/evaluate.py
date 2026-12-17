"""汇总评估：读取 checkpoints 与 results/runs，统一生成 results/metrics.csv。

也负责重排序（alpha 网格）评估，以及给 UI 用的图表数据落盘。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.metrics import evaluate_model, make_matrix_score_fn
from models import MODEL_REGISTRY
from recommender.reranker import CANDIDATE_LIMIT
from training.data import PROJECT_ROOT, load_dataset

METRIC_COLS = [
    "recall@10", "recall@20", "ndcg@10", "ndcg@20",
    "precision@10", "precision@20",
    "coverage@10", "coverage@20",
    "avg_popularity@10", "avg_popularity@20",
    "tail_coverage@10", "tail_coverage@20",
    "tail_ratio@10", "tail_ratio@20",
]


def _model_kwargs(name: str, ckpt: dict, ds):
    cfg = ckpt["config"]
    mc = cfg["model"]
    kwargs = dict(
        n_users=ds.n_users, n_items=ds.n_items,
        embedding_dim=mc["embedding_dim"], n_layers=mc["n_layers"],
    )
    if name in {"lightgcn", "xsim_gcl", "ig_xrec"}:
        kwargs["norm_adj"] = ds.norm_adj
    if name == "ig_xrec":
        kwargs["genre_mat"] = torch.from_numpy(ds.genre_matrix)
        kwargs["genre_hidden"] = mc.get("genre_hidden", 64)
    return kwargs


def embeddings_from_checkpoint(name: str, ckpt_path: Path, ds, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MODEL_REGISTRY[name](**_model_kwargs(name, ckpt, ds))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        ue, ie = model.forward()
        ue = ue.detach().cpu().numpy().astype(np.float32)
        ie = ie.detach().cpu().numpy().astype(np.float32)
    return ue, ie, ckpt


def evaluate_all(
    data_dir: str = "data/processed/ml1m",
    tag: str = "2024",
    alphas: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2),
    models: tuple[str, ...] = ("popularity", "bpr_mf", "lightgcn", "xsim_gcl", "ig_xrec"),
    out_csv: str | Path = "results/metrics.csv",
) -> pd.DataFrame:
    ds = load_dataset(data_dir)
    train_pos = [set(row.tolist()) for row in ds.train_by_user]
    seen_test = [train_pos[u] | {int(ds.val_pairs[u, 1])} for u in range(ds.n_users)]

    rows: list[dict] = []
    for name in models:
        if name == "popularity":
            pop = ds.pop_train.astype(np.float32)
            sfn = lambda users: np.tile(pop, (len(users), 1))
            meta_row = {"best_epoch": None, "epochs_run": 0, "train_time_sec": 0.0, "seed": None}
        else:
            ckpt_path = PROJECT_ROOT / "checkpoints" / f"{name}_{tag}.pt"
            if not ckpt_path.exists():
                print(f"[skip] {name}: 缺少 {ckpt_path.name}")
                continue
            ue, ie, ckpt = embeddings_from_checkpoint(name, ckpt_path, ds)
            base = make_matrix_score_fn(ue, ie)
            sfn = base
            run_json = PROJECT_ROOT / "results" / "runs" / f"{name}_{tag}.json"
            run = json.loads(run_json.read_text(encoding="utf-8")) if run_json.exists() else {}
            meta_row = {
                "best_epoch": ckpt.get("best_epoch"),
                "epochs_run": run.get("epochs_run"),
                "train_time_sec": round(float(ckpt.get("train_time_sec", 0.0)), 1),
                "seed": ckpt.get("seed"),
            }

        # 基础排序
        val_m = evaluate_model(sfn, train_pos, ds.val_pairs, ds.n_items, popularity=ds.pop_train)
        test_m = evaluate_model(sfn, seen_test, ds.test_pairs, ds.n_items, popularity=ds.pop_train)
        rows.append({
            "model": name, "variant": "base", "alpha": 0.0, "n_seeds": 1,
            **{k: val_m[k] for k in METRIC_COLS},
            **{f"test_{k}": test_m[k] for k in METRIC_COLS},
            **meta_row,
        })

        # 重排序网格（仅对有训练的模型；Popularity 不重排）
        if name != "popularity":
            for alpha in alphas:
                if alpha == 0.0:
                    continue
                v = evaluate_model(sfn, train_pos, ds.val_pairs, ds.n_items, popularity=ds.pop_train, rerank_alpha=alpha)
                t = evaluate_model(sfn, seen_test, ds.test_pairs, ds.n_items, popularity=ds.pop_train, rerank_alpha=alpha)
                rows.append({
                    "model": f"{name}+rerank", "variant": "rerank", "alpha": alpha,
                    "n_seeds": 1, "candidate_limit": CANDIDATE_LIMIT,
                    **{k: v[k] for k in METRIC_COLS},
                    **{f"test_{k}": t[k] for k in METRIC_COLS},
                    **meta_row,
                })

    df = pd.DataFrame(rows)
    out = Path(out_csv)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[metrics.csv] {len(df)} 行 -> {out}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2024")
    ap.add_argument("--data-dir", default="data/processed/ml1m")
    ap.add_argument("--alphas", default="0.0,0.05,0.1,0.2")
    args = ap.parse_args()
    alphas = tuple(float(x) for x in args.alphas.split(",") if x.strip())
    df = evaluate_all(args.data_dir, args.tag, alphas)
    show = ["model", "variant", "alpha", "recall@20", "ndcg@20", "tail_coverage@20", "test_recall@20"]
    print(df[show].to_string(index=False))


if __name__ == "__main__":
    main()
