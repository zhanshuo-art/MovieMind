"""图传播工具：同时兼容稀疏与稠密邻接。

CPU 实测（9159×9159, nnz=1.12M, d=64）：稀疏 mm 116 ms，稠密 mm 28 ms。
稠密邻接占 335 MB，本机内存可承受，因此训练默认走稠密以获得约 4× 加速。
"""
from __future__ import annotations

import torch


def spread(adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if adj.layout == torch.sparse_coo or adj.layout == torch.sparse_csr:
        return torch.sparse.mm(adj, x)
    return adj @ x


def propagate(adj: torch.Tensor, emb: torch.Tensor, n_layers: int) -> torch.Tensor:
    """返回 n_layers 层传播后的层均值表示 (N, d)。"""
    embs = [emb]
    x = emb
    for _ in range(n_layers):
        x = spread(adj, x)
        embs.append(x)
    return torch.stack(embs, dim=1).mean(dim=1)


def make_dense(adj: torch.Tensor) -> torch.Tensor:
    return adj.to_dense() if adj.layout != torch.strided else adj


def perturb(x: torch.Tensor, eps: float) -> torch.Tensor:
    """XSimGCL 式表示扰动：噪声归一化到固定模长 eps 后相加。

    必须用噪声自身的范数归一化。若改用 x 的范数归一化，扰动强度会随嵌入
    范数变化（初始化时约为 eps 的 2.9 倍，训练后期又趋近于 0），
    表现为 BPR 损失卡在 ln2、对比损失不下降。
    """
    noise = torch.rand_like(x) - 0.5
    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8) * eps
    return x + noise
