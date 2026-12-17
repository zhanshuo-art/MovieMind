"""统一训练脚本。

用法（项目根目录下）：
    D:/anaconda/python.exe -m training.train --model lightgcn
    D:/anaconda/python.exe -m training.train --model xsim_gcl --epochs 2 --tag smoke

产物：
    results/logs/{model}_{tag}.jsonl      逐 epoch 训练日志
    results/runs/{model}_{tag}.json       最终 val/test 指标 + 运行元信息
    checkpoints/{model}_{tag}.pt          最优权重 + 配置 + 指标
其中正式实验 tag = seed（如 2024），冒烟实验 tag = "seed2024_smoke"。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluation.metrics import evaluate_model, make_matrix_score_fn
from models import MODEL_REGISTRY
from training.data import (
    PROJECT_ROOT,
    build_user_genre_profile,
    load_dataset,
)
from training.early_stopping import EarlyStopping
from training.losses import bpr_loss, infonce_loss, intent_alignment_loss, l2_reg
from training.sampler import BPRSampler

GRAPH_MODELS = {"lightgcn", "xsim_gcl", "ig_xrec"}
CL_MODELS = {"xsim_gcl", "ig_xrec"}


def load_config(path: str | Path = "configs/base.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(name: str, ds, cfg: dict, device: torch.device):
    mc = cfg["model"]
    kwargs = dict(
        n_users=ds.n_users,
        n_items=ds.n_items,
        embedding_dim=mc["embedding_dim"],
        n_layers=mc["n_layers"],
    )
    if name in GRAPH_MODELS:
        adj = ds.norm_adj
        if mc.get("dense_adj", True):
            from models.propagate import make_dense
            adj = make_dense(adj)
        kwargs["norm_adj"] = adj
    if name == "ig_xrec":
        kwargs["genre_mat"] = torch.from_numpy(ds.genre_matrix)
        kwargs["genre_hidden"] = mc.get("genre_hidden", 64)
    model = MODEL_REGISTRY[name](**kwargs).to(device)
    return model


def score_fn_from_model(model, device, n_items: int):
    model.eval()
    with torch.no_grad():
        ue, ie = model.forward()
    ue = ue.detach().cpu().numpy().astype(np.float32)
    ie = ie.detach().cpu().numpy().astype(np.float32)
    model.train()
    return make_matrix_score_fn(ue, ie)


def train_one(
    model_name: str,
    cfg: dict | None = None,
    epochs: int | None = None,
    seed: int | None = None,
    tag: str | None = None,
    data_dir: str = "data/processed/ml1m",
    verbose: bool = True,
) -> dict:
    cfg = cfg or load_config()
    mc = cfg["model"]
    seed = int(seed if seed is not None else mc["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    device = torch.device("cpu")
    ds = load_dataset(data_dir)
    model = build_model(model_name, ds, cfg, device)
    sampler = BPRSampler(ds.train_pairs, ds.n_items, seed=seed)

    user_genre = torch.from_numpy(build_user_genre_profile(ds.train_by_user, ds.genre_matrix))
    user_genre_sets = [set(row.tolist()) for row in ds.train_by_user]

    opt = torch.optim.Adam(model.parameters(), lr=mc["lr"])
    es = EarlyStopping(patience=mc["patience"], mode="max")
    n_epochs = int(epochs if epochs is not None else mc["epochs"])

    tag = tag or str(seed)
    log_dir = PROJECT_ROOT / "results" / "logs"
    run_dir = PROJECT_ROOT / "results" / "runs"
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    for d in (log_dir, run_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{model_name}_{tag}.jsonl"
    log_path.write_text("", encoding="utf-8")

    train_t0 = time.perf_counter()
    best_state = None
    epoch_records = []
    for epoch in range(1, n_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = total_bpr = total_cl = total_intent = 0.0
        n_batches = max(1, len(sampler) // mc["batch_size"])
        for _ in range(n_batches):
            u, i, j = sampler.sample_batch(mc["batch_size"])
            ut = torch.from_numpy(u)
            it = torch.from_numpy(i)
            jt = torch.from_numpy(j)
            if model_name in CL_MODELS:
                (mu, mi), (pu, pi) = model.forward_with_views(eps=mc.get("eps", 0.1))
            else:
                mu, mi = model.forward()
            loss_bpr = bpr_loss(mu[ut], mi[it], mi[jt])
            loss = loss_bpr
            loss_cl = torch.zeros(())
            loss_intent = torch.zeros(())
            if model_name in CL_MODELS:
                loss_cl = torch.zeros(())
                # InfoNCE 是 O(B²)：CPU 实测 B=4096 时每步约 122ms，成为主要瓶颈。
                # 因此在 batch 内随机子采样 cl_sample_size 个样本计算对比损失
                # （1024 个负样本，仍是有效 InfoNCE；该偏离在报告中说明）。
                B = len(ut)
                n_cl = min(B, int(mc.get("cl_sample_size", 1024)))
                sel = torch.randperm(B)[:n_cl]
                us, is_ = ut[sel], it[sel]
                loss_cl = infonce_loss(pu[us], mu[us], mc["contrastive_temperature"]) + \
                          infonce_loss(pi[is_], mi[is_], mc["contrastive_temperature"])
                loss = loss + mc["lambda_cl"] * loss_cl
            if model_name == "ig_xrec" and mc["lambda_intent"] != 0:
                collab, intent = model.intent_views(ut, user_genre)
                loss_intent = intent_alignment_loss(collab, intent)
                loss = loss + mc["lambda_intent"] * loss_intent
            # L2 正则必须按 batch 归一化。若直接对全部嵌入求和（(n_u+n_i)·d 项），
            # wd=1e-4 时该项约为 0.59，与 BPR 损失同量级，会把嵌入整体压向 0，
            # 表现为损失恒等于 ln2。此处按 2·batch 归一化（LightGCN 官方实现的做法）。
            if hasattr(model, "ego_emb"):
                reg = l2_reg(model.ego_emb.weight)
            else:
                reg = l2_reg(model.user_emb.weight, model.item_emb.weight)
            loss = loss + mc["weight_decay"] * reg / (2.0 * len(ut))

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.detach().item()
            total_bpr += loss_bpr.detach().item()
            total_cl += loss_cl.detach().item()
            total_intent += loss_intent.detach().item()

        eval_t0 = time.perf_counter()
        sfn = score_fn_from_model(model, device, ds.n_items)
        val_metrics = evaluate_model(
            sfn, user_genre_sets, ds.val_pairs, ds.n_items,
            popularity=ds.pop_train,
        )
        eval_time = time.perf_counter() - eval_t0
        ep_time = time.perf_counter() - ep_t0

        rec = {
            "epoch": epoch,
            "model": model_name,
            "seed": seed,
            "train_loss": total_loss / n_batches,
            "loss_bpr": total_bpr / n_batches,
            "loss_cl": total_cl / n_batches,
            "loss_intent": total_intent / n_batches,
            "val_recall@20": val_metrics["recall@20"],
            "val_ndcg@20": val_metrics["ndcg@20"],
            "val_recall@10": val_metrics["recall@10"],
            "val_ndcg@10": val_metrics["ndcg@10"],
            "epoch_time_sec": round(ep_time, 2),
            "eval_time_sec": round(eval_time, 2),
        }
        epoch_records.append(rec)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if verbose:
            print(f"[{model_name}/{tag}] ep{epoch:3d} loss={rec['train_loss']:.4f} "
                  f"val R@20={rec['val_recall@20']:.4f} N@20={rec['val_ndcg@20']:.4f} "
                  f"({ep_time:.1f}s)", flush=True)

        stop = es.step(val_metrics["ndcg@20"], model, epoch)
        if stop:
            if verbose:
                print(f"[{model_name}/{tag}] early stop @ep{epoch}, best ep{es.best_epoch}", flush=True)
            break

    train_time = time.perf_counter() - train_t0
    if es.best_state is not None:
        model.load_state_dict(es.best_state)

    sfn = score_fn_from_model(model, device, ds.n_items)
    val_final = evaluate_model(sfn, user_genre_sets, ds.val_pairs, ds.n_items, popularity=ds.pop_train)
    seen_test = [user_genre_sets[u] | {int(ds.val_pairs[u, 1])} for u in range(ds.n_users)]
    test_final = evaluate_model(sfn, seen_test, ds.test_pairs, ds.n_items, popularity=ds.pop_train)

    epochs_run = len(epoch_records)
    result = {
        "model": model_name,
        "seed": seed,
        "tag": tag,
        "n_seeds": 1,
        "best_epoch": es.best_epoch,
        "epochs_run": epochs_run,
        "early_stopped": epochs_run < n_epochs,
        "train_time_sec": round(train_time, 1),
        "epoch_time_mean_sec": round(float(np.mean([r["epoch_time_sec"] for r in epoch_records])), 2),
        "val": val_final,
        "test": test_final,
        "config": cfg,
        "data_meta": ds.meta,
    }
    with open(run_dir / f"{model_name}_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    torch.save(
        {
            "model_name": model_name,
            "state_dict": model.state_dict(),
            "config": cfg,
            "metrics": {"val": val_final, "test": test_final},
            "best_epoch": es.best_epoch,
            "seed": seed,
            "n_users": ds.n_users,
            "n_items": ds.n_items,
            "genres": ds.genres,
            "tag": tag,
            "train_time_sec": train_time,
        },
        ckpt_dir / f"{model_name}_{tag}.pt",
    )
    if verbose:
        print(f"[{model_name}/{tag}] done in {train_time/60:.1f} min | "
              f"test R@20={test_final['recall@20']:.4f} N@20={test_final['ndcg@20']:.4f}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bpr_mf", "lightgcn", "xsim_gcl", "ig_xrec"])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default=None, help="输出后缀；冒烟实验请用 _smoke 结尾")
    ap.add_argument("--data-dir", default="data/processed/ml1m")
    args = ap.parse_args()
    train_one(args.model, load_config(args.config), args.epochs, args.seed,
              args.tag, args.data_dir)


if __name__ == "__main__":
    main()
