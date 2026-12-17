"""Plot held-out results from the static popularity exposure audit."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from training.data import PROJECT_ROOT


def main() -> None:
    data = pd.read_csv(PROJECT_ROOT / "results/popularity_exposure_audit.csv")
    data = data[data["split"] == "test"]
    installed = set(font_manager.get_font_names())
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC"):
        if family in installed:
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    plt.rcParams["pdf.fonttype"] = 42
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.45))
    for model, label, color in (
        ("xsim_gcl", "XSimGCL", "#3263b2"), ("ig_xrec", "IG-XRec", "#7848bc"),
    ):
        subset = data[data["model"] == model].sort_values("alpha")
        for axis, key, name in zip(
            axes, ("recall@20","tail_coverage@20","high_proxy_exposure_share"),
            ("命中率 Recall@20","长尾覆盖@20","高五星代理组曝光占比"),
        ):
            axis.plot(subset["alpha"], subset[key], "o-", lw=2.1, color=color, label=label)
            axis.set_title(name, fontsize=12, pad=9)
            axis.set_xlabel("重排系数 α")
            axis.set_xticks([0,.05,.1,.2])
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axis.grid(alpha=.2)
    figure.suptitle("长尾重排如何改变命中、覆盖和评分代理曝光", fontsize=17, weight="bold")
    figure.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="lower center",
                  bbox_to_anchor=(.5,.048), frameon=False)
    figure.text(.5,.022,"MovieLens 1M 测试集 · 评分代理仅用训练正反馈构建 · s = seed 2024".replace("s = ",""),
                ha="center",fontsize=9)
    figure.tight_layout(rect=(0,.15,1,.90))
    out=PROJECT_ROOT/"assets/result_charts/popularity_exposure_audit"
    figure.savefig(out.with_suffix(".png"),dpi=190,bbox_inches="tight",pad_inches=.19)
    figure.savefig(out.with_suffix(".pdf"),bbox_inches="tight",pad_inches=.19)
    plt.close(figure)


if __name__ == "__main__":
    main()
