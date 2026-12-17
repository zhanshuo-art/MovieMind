"""Create optimization figures from the measured IG-XRec checkpoint slice."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from training.data import PROJECT_ROOT

ROOT = PROJECT_ROOT / "assets" / "optimization"
INK = "#17243b"
ACCENT = "#6b42c1"
GOLD = "#efac3c"


def finish(fig, name: str) -> None:
    fig.savefig(ROOT / f"{name}.png", dpi=190, bbox_inches="tight", pad_inches=.22)
    fig.savefig(ROOT / f"{name}.pdf", bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    fonts = set(font_manager.get_font_names())
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC"):
        if name in fonts:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            break
    plt.rcParams.update({"pdf.fonttype": 42, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    data = pd.read_csv(PROJECT_ROOT / "results/igxrec_loss_slice.csv")
    pivot = data.pivot(index="b", columns="a", values="loss")
    x, y = np.meshgrid(pivot.columns, pivot.index)
    z = pivot.to_numpy()
    center = data.query("a == 0 and b == 0").iloc[0]
    low = data.loc[data.loss.idxmin()]

    fig = plt.figure(figsize=(10.5, 7.4), layout="constrained")
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    surface = ax.plot_surface(x, y, z, cmap="viridis", edgecolor=(.09,.15,.26,.22),
                              linewidth=.24, alpha=.91, zorder=1)
    ax.scatter(center.a, center.b, center.loss, c=GOLD, edgecolors=INK, s=90, depthshade=False, zorder=4,
               label=f"正式检查点：{center.loss:.3f}")
    ax.scatter(low.a, low.b, low.loss, c="white", edgecolors=INK, marker="D", s=52, depthshade=False, zorder=4,
               label=f"网格最低：{low.loss:.3f}")
    ax.set(xlabel="a · 梯度方向", ylabel="b · 正交方向", zlabel="联合训练损失")
    ax.view_init(elev=31, azim=-128)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.colorbar(surface, ax=ax, pad=.09, shrink=.61, label="联合训练损失")
    fig.suptitle("IG-XRec 联合损失曲面", fontsize=21, color=INK, fontweight="bold")
    ax.set_title("同一正式权重附近的二维参数切片 · 725 个实测点", fontsize=11, pad=14)
    finish(fig, "01_loss_surface")

    fig, ax = plt.subplots(figsize=(9.1, 6.5), layout="constrained")
    levels = np.unique(np.r_[np.linspace(z.min(), .82, 11), np.linspace(.83,z.max(),10)])
    fill = ax.contourf(x,y,z,levels=levels,cmap="viridis",extend="both")
    lines = ax.contour(x,y,z,levels=[.56,.60,.67,.77,1.0,1.4,1.8,2.1],colors="#ffffff",linewidths=.65)
    ax.clabel(lines,fontsize=8,fmt="%.2f")
    ax.scatter(center.a, center.b,c=GOLD,edgecolors=INK,s=115,zorder=4,label=f"正式检查点 {center.loss:.3f}")
    ax.scatter(low.a,low.b,c="white",edgecolors=INK,marker="D",s=62,zorder=4,label=f"网格最低 {low.loss:.3f}")
    ax.axvline(0,c="#ffffff",lw=.6,alpha=.6)
    ax.axhline(0,c="#ffffff",lw=.6,alpha=.6)
    ax.set(xlabel="a · 梯度方向", ylabel="b · 正交方向")
    ax.legend(loc="upper right",fontsize=9,framealpha=.95)
    fig.colorbar(fill,ax=ax,label="联合训练损失")
    ax.set_title("同一损失曲面的二维等高线", fontsize=19,fontweight="bold",pad=15)
    finish(fig, "02_loss_contours")

    zoom = pivot.loc[:, pivot.columns <= -0.75]
    xz, yz = np.meshgrid(zoom.columns, zoom.index)
    fig, ax = plt.subplots(figsize=(8.9, 6.3), layout="constrained")
    zoom_levels = np.linspace(zoom.to_numpy().min(), zoom.to_numpy().max(), 18)
    fill = ax.contourf(xz, yz, zoom.to_numpy(), levels=zoom_levels, cmap="viridis")
    lines = ax.contour(xz, yz, zoom.to_numpy(), levels=zoom_levels[2::3],
                       colors="white", linewidths=.68)
    ax.clabel(lines, fontsize=8, fmt="%.3f")
    ax.scatter(low.a, low.b, c="white", edgecolors=INK, marker="D", s=85,
               label=f"网格最低 {low.loss:.3f}")
    ax.set(xlabel="a · 梯度方向", ylabel="b · 正交方向")
    ax.set_title("低损失区域局部放大", fontsize=19, fontweight="bold", pad=15)
    ax.legend(framealpha=.95, loc="upper right")
    fig.colorbar(fill, ax=ax, label="联合训练损失")
    finish(fig, "05_low_loss_zoom")

    fig, ax = plt.subplots(figsize=(8.9, 4.85), layout="constrained")
    margin=np.linspace(-6,6,300)
    loss=np.logaddexp(0,-margin)
    ax.plot(margin,loss,color=ACCENT,lw=3)
    ax.scatter([0],[np.log(2)],color=GOLD,edgecolor=INK,s=75,zorder=3)
    ax.annotate("正负电影同分",xy=(0,np.log(2)),xytext=(1.4,2.4),
                arrowprops=dict(arrowstyle="->",color=INK),color=INK)
    ax.set(xlabel="分数差  Δ = 正样本分数 − 负样本分数",ylabel="单样本 BPR 损失")
    ax.set_title("BPR 损失函数",fontsize=19,fontweight="bold",pad=12)
    ax.grid(alpha=.22)
    finish(fig,"03_bpr_objective")

    table=pd.read_csv(PROJECT_ROOT / "results/metrics.csv")
    subset=table[table.model!="popularity"].copy()
    subset["model"]=subset.model.str.replace("+rerank","",regex=False)
    cols=["ndcg@20","tail_coverage@20"]
    values=subset[cols]
    norm=(values-values.min())/(values.max()-values.min())
    weight=np.linspace(0,1,201)
    fig, ax=plt.subplots(figsize=(9,5.1),layout="constrained")
    colors={"bpr_mf":"#b65b12","lightgcn":"#118485","xsim_gcl":"#3768b5","ig_xrec":ACCENT}
    names={"bpr_mf":"BPR-MF","lightgcn":"LightGCN","xsim_gcl":"XSimGCL","ig_xrec":"IG-XRec"}
    for model,group in subset.groupby("model"):
        v=norm.loc[group.index].to_numpy()
        utility=(1-weight[None,:])*v[:,0,None]+weight[None,:]*v[:,1,None]
        ax.plot(weight,utility.max(axis=0),color=colors[model],label=names[model],
                lw=2.8 if model=="ig_xrec" else 1.7)
    ax.set(xlabel="长尾覆盖权重 w",ylabel="最高综合目标 J",ylim=(0,1.04))
    ax.set_title("模型的最优目标值随偏好权重如何变化",fontsize=18,fontweight="bold",pad=12)
    ax.legend(ncols=2,loc="lower right")
    ax.grid(alpha=.22)
    fig.text(.02,.01,"验证集 · 每个 w 只在 α ∈ {0, 0.05, 0.10, 0.20} 中取最高值。",fontsize=9,color=INK)
    finish(fig,"04_utility_envelope")
    print(f"points={len(data)}, anchor={center.loss:.6f}, sampled_min={low.loss:.6f} @ ({low.a}, {low.b})")


if __name__ == "__main__":
    main()
