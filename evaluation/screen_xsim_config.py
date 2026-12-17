"""Short, fixed-budget validation sweep for the XSimGCL-style baseline."""
from __future__ import annotations

import copy
import json

import pandas as pd

from training.data import PROJECT_ROOT
from training.train import load_config, train_one

EPOCHS = 2
SEED = 2024
VARIANTS = (
    ("dim32", {"embedding_dim": 32}),
    ("layers3", {"n_layers": 3}),
    ("cl05", {"lambda_cl": 0.05}),
)


def main() -> None:
    config = load_config()
    log = PROJECT_ROOT / "results/logs/xsim_gcl_2024.jsonl"
    baseline = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    baseline = [row for row in baseline if row["epoch"] <= EPOCHS and row["seed"] == SEED]
    if len(baseline) != EPOCHS:
        raise ValueError("Expected the first two epochs of the seed-2024 main run")
    best = max(baseline, key=lambda row: row["val_ndcg@20"])
    settings = ("embedding_dim", "n_layers", "lambda_cl")
    rows = [{
        "variant": "baseline",
        **{key: config["model"][key] for key in settings},
        "seed": SEED,
        "epochs": EPOCHS,
        "best_epoch": best["epoch"],
        "val_recall@20": best["val_recall@20"],
        "val_ndcg@20": best["val_ndcg@20"],
    }]
    out = PROJECT_ROOT / "results/xsim_config_screen.csv"
    for name, adjustment in VARIANTS:
        cfg = copy.deepcopy(config)
        cfg["model"].update(adjustment)
        run = train_one("xsim_gcl", cfg, EPOCHS, SEED, f"screen_{name}_{SEED}")
        rows.append({
            "variant": name,
            **{key: cfg["model"][key] for key in settings},
            "seed": SEED,
            "epochs": EPOCHS,
            "best_epoch": run["best_epoch"],
            "val_recall@20": run["val"]["recall@20"],
            "val_ndcg@20": run["val"]["ndcg@20"],
        })
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
