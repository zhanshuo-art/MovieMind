"""Measure a two-direction slice through a trained IG-XRec objective."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from evaluation.evaluate import _model_kwargs
from models.ig_xrec import IGXRec
from models.propagate import perturb, propagate
from training.data import PROJECT_ROOT, build_user_genre_profile, load_dataset
from training.losses import bpr_loss, infonce_loss, intent_alignment_loss
from training.sampler import BPRSampler


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(2024)
    ds = load_dataset()
    checkpoint = torch.load(PROJECT_ROOT / "checkpoints/ig_xrec_2024.pt",
                            map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]["model"]
    model = IGXRec(**_model_kwargs("ig_xrec", checkpoint, ds))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    anchor = model.ego_emb.weight.detach()
    B = cfg["batch_size"]
    M = cfg["cl_sample_size"]
    u, i, j = [torch.from_numpy(index) for index in
               BPRSampler(ds.train_pairs, ds.n_items, seed=2024).sample_batch(B)]
    i, j = i + ds.n_users, j + ds.n_users
    positions = torch.randperm(B)[:M]
    users, movies = u[positions], i[positions]
    profile = torch.from_numpy(build_user_genre_profile(ds.train_by_user, ds.genre_matrix))

    def graph(x):
        return propagate(ds.norm_adj, x, cfg["n_layers"])

    with torch.no_grad():
        intent = model.intent(profile[u])
        noise = perturb(torch.zeros_like(anchor), cfg["eps"])
        projected_noise = graph(noise)

    def components(embedding, clean):
        disturbed = clean + projected_noise
        ranking = bpr_loss(clean[u], clean[i], clean[j])
        contrast = infonce_loss(disturbed[users], clean[users], cfg["contrastive_temperature"])
        contrast += infonce_loss(disturbed[movies], clean[movies], cfg["contrastive_temperature"])
        align = intent_alignment_loss(clean[u], intent)
        regularizer = cfg["weight_decay"] * embedding.square().sum() / (2 * B)
        total = ranking + cfg["lambda_cl"] * contrast + cfg["lambda_intent"] * align + regularizer
        return total, ranking, contrast, align, regularizer

    center = anchor.clone().requires_grad_()
    center_loss = components(center, graph(center))[0]
    gradient, = torch.autograd.grad(center_loss, center)
    d1 = F.normalize(gradient.reshape(-1), dim=0).reshape_as(anchor)
    raw = torch.randn_like(anchor)
    d2 = F.normalize((raw - (raw * d1).sum() * d1).reshape(-1), dim=0).reshape_as(anchor)
    assert abs(float((d1 * d2).sum())) < 1e-5
    scale = 0.30 * anchor.norm()
    d1, d2 = d1 * scale, d2 * scale

    with torch.no_grad():
        baseline, view1, view2 = (graph(x) for x in (anchor, d1, d2))
        assert torch.allclose(graph(anchor + d1 + d2), baseline + view1 + view2, atol=1e-5)
        horizontal = np.arange(-20, 9) / 8
        vertical = np.linspace(-2, 2, 25)
        rows = []
        for v in vertical:
            for u_coord in horizontal:
                values = components(anchor + u_coord * d1 + v * d2,
                                    baseline + u_coord * view1 + v * view2)
                rows.append((u_coord, v, *(float(x) for x in values)))

    result = pd.DataFrame(rows, columns=["a", "b", "loss", "bpr", "infonce", "alignment", "regularizer"])
    assert np.isfinite(result.to_numpy()).all()
    assert abs(result.loc[(result.a == 0) & (result.b == 0), "loss"].item() - center_loss.item()) < 1e-5
    result.to_csv(Path(PROJECT_ROOT / "results/igxrec_loss_slice.csv"), index=False)
    print(result.loc[result["loss"].idxmin()].to_string())


if __name__ == "__main__":
    main()
