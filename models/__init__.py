"""MovieMind 模型包。

所有模型统一实现：
    __init__(n_users, n_items, **kwargs)
    forward() -> (user_emb, item_emb)    # 已做层聚合
    score(users, items) -> Tensor        # 点积打分
"""
from .bpr_mf import BPRMF
from .lightgcn import LightGCN
from .xsim_gcl import XSimGCL
from .ig_xrec import IGXRec

__all__ = ["BPRMF", "LightGCN", "XSimGCL", "IGXRec"]

MODEL_REGISTRY = {
    "bpr_mf": BPRMF,
    "lightgcn": LightGCN,
    "xsim_gcl": XSimGCL,
    "ig_xrec": IGXRec,
}
