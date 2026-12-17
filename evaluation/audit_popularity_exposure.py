"""Paper-inspired audit of exposure and a training-rating proxy.

This audits the existing static reranker. It does not estimate TIDE's
dynamic conformity component or reproduce TIDE.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.evaluate import embeddings_from_checkpoint
from evaluation.metrics import evaluate_model, make_matrix_score_fn
from training.data import PROJECT_ROOT, load_dataset

ALPHAS = (0.0, 0.05, 0.10, 0.20)
MIN_POSITIVES = 20


def rating_proxy(ds) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Read ratings exclusively for the exact pairs in the training split."""
    root = PROJECT_ROOT
    raw = pd.read_csv(root / "data/raw/ml-1m/ratings.dat", sep="::", engine="python",
                      usecols=[0, 1, 2], names=["user_id", "movie_id", "rating", "timestamp"])
    users = pd.read_csv(root / "data/processed/ml1m/users.csv").sort_values("user_idx")
    movies = ds.items_df.sort_values("item_idx")
    uid, iid = ds.train_pairs.T
    keys = pd.DataFrame({
        "user_id": users["user_id"].to_numpy()[uid],
        "movie_id": movies["movie_id"].to_numpy()[iid],
    })
    mapped = keys.merge(raw, how="left", on=["user_id", "movie_id"],
                        validate="one_to_one", sort=False)
    ratings = mapped["rating"].to_numpy()
    if len(ratings) != ds.n_train or not np.isin(ratings, [4, 5]).all():
        raise ValueError("Training pairs do not match the positive raw ratings")
    n = np.bincount(iid, minlength=ds.n_items)
    if not np.array_equal(n, ds.pop_train):
        raise ValueError("Training popularity does not agree with the rating proxy")
    fives = np.bincount(iid, weights=ratings == 5, minlength=ds.n_items)
    share = np.divide(fives, n, out=np.zeros_like(fives), where=n > 0)
    eligible = n >= MIN_POSITIVES
    threshold = float(np.quantile(share[eligible], .75))
    return share, eligible, eligible & (share >= threshold), threshold


def main() -> None:
    ds = load_dataset()
    root = PROJECT_ROOT
    share, eligible, high, threshold = rating_proxy(ds)
    train = [set(row.tolist()) for row in ds.train_by_user]
    split = {
        "validation": (train, ds.val_pairs),
        "test": ([seen | {int(ds.val_pairs[u, 1])} for u, seen in enumerate(train)], ds.test_pairs),
    }
    res = []
    for model in ("xsim_gcl", "ig_xrec"):
        user, item, _ = embeddings_from_checkpoint(model, root / f"checkpoints/{model}_2024.pt", ds)
        score = make_matrix_score_fn(user, item)
        for name, (seen, pairs) in split.items():
            for alpha in ALPHAS:
                scores = evaluate_model(score, seen, pairs, ds.n_items, topk=(20,),
                                        popularity=ds.pop_train, rerank_alpha=alpha, return_lists=True)
                ranked = scores["_lists"].ravel()
                ranked = ranked[ranked >= 0]
                comparable = ranked[eligible[ranked]]
                res.append({
                    "model": model, "split": name, "alpha": alpha,
                    "recall@20": scores["recall@20"], "ndcg@20": scores["ndcg@20"],
                    "tail_coverage@20": scores["tail_coverage@20"],
                    "mean_train_popularity": scores["avg_popularity@20"],
                    "eligible_exposure_share": len(comparable) / len(ranked),
                    "mean_5star_share_given_eligible": share[comparable].mean(),
                    "high_proxy_exposure_share": high[ranked].mean(),
                    "min_train_positives": MIN_POSITIVES, "proxy_threshold": threshold,
                    "eligible_movies": int(eligible.sum()), "high_proxy_movies": int(high.sum()),
                })
    output = pd.DataFrame(res)
    output.to_csv(root / "results/popularity_exposure_audit.csv", index=False)
    print(output[output["split"] == "test"].to_string(index=False))


if __name__ == "__main__":
    main()
