"""实验展示：数据集统计、模型对比、指标图表、训练曲线、热门/长尾分布。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services import data_service as ds
from ui.components import empty_state
from ui.objective import objective_chart, objective_points
from ui.theme import (ACCENT, MODEL_COLORS, MUTED, PLOTLY_LAYOUT, PRIMARY,
                      note, plotly_layout, section, stat_row)

METRIC_CHOICES = {
    "test_recall@20": "命中率（前20）",
    "test_ndcg@20": "排名得分（前20）",
    "test_recall@10": "命中率（前10）",
    "test_ndcg@10": "排名得分（前10）",
    "test_tail_coverage@20": "长尾覆盖率（前20）",
    "test_coverage@20": "电影覆盖率（前20）",
    "test_avg_popularity@20": "平均流行度（前20）",
}


def _base_rows(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["variant"] == "base"].copy()
    sub["label"] = sub["model"].map(lambda m: ds.MODEL_LABELS.get(m, m))
    return sub.sort_values("label")


def _grouped_bar(df: pd.DataFrame, metrics: list[str]) -> go.Figure:
    fig = go.Figure()
    palette = ["#22D3EE", "#8B5CF6", "#F59E0B", "#F472B6"]
    for color, m in zip(palette, metrics):
        if m not in df.columns:
            continue
        fig.add_trace(go.Bar(
            name=METRIC_CHOICES.get(m, m),
            x=df["label"], y=df[m],
            marker_color=color,
            text=[f"{v:.4f}" for v in df[m]],
            textposition="outside",
            hovertemplate="%{x}<br>" + METRIC_CHOICES.get(m, m) + ": %{y:.4f}<extra></extra>",
        ))
    fig.update_layout(**plotly_layout(barmode="group", height=420,
                                      yaxis=dict(title="指标值")))
    return fig


def _single_metric_bar(df: pd.DataFrame, metric: str) -> go.Figure:
    colors = [MODEL_COLORS.get(lbl, PRIMARY) for lbl in df["label"]]
    fig = go.Figure(go.Bar(
        x=df["label"], y=df[metric], marker_color=colors,
        text=[f"{v:.4f}" for v in df[metric]], textposition="outside",
        hovertemplate="%{x}: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(height=360,
                                      yaxis=dict(title=METRIC_CHOICES.get(metric, metric))))
    return fig


def _training_curve(log: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=log["epoch"], y=log["train_loss"], name="训练损失",
        line=dict(color="#F59E0B", width=2), yaxis="y1",
    ))
    if "val_ndcg@20" in log:
        fig.add_trace(go.Scatter(
            x=log["epoch"], y=log["val_ndcg@20"], name="验证排名得分（前20）",
            line=dict(color=ACCENT, width=2), yaxis="y2",
        ))
    fig.update_layout(**plotly_layout(
        height=340,
        title=dict(text=f"{ds.MODEL_LABELS.get(model, model)} 训练过程"),
        yaxis=dict(title="训练损失", gridcolor="#21262D"),
        yaxis2=dict(title="验证排名得分（前20）", overlaying="y", side="right",
                    gridcolor="rgba(0,0,0,0)", showgrid=False),
        legend=dict(orientation="h"),
    ))
    return fig


def _pop_distribution(dist: pd.DataFrame) -> go.Figure:
    thr = float(dist["threshold"].iloc[0])
    colors = [ACCENT if s == "长尾" else PRIMARY for s in dist["segment"]]
    fig = go.Figure(go.Bar(
        x=dist["pop"], y=dist["count"], marker_color=colors,
        hovertemplate="流行度≈%{x:.0f}<br>电影数 %{y}<extra></extra>",
    ))
    fig.add_vline(x=thr, line_dash="dash", line_color="#F59E0B",
                  annotation_text=f"P80 = {thr:.0f}", annotation_font_color="#F59E0B")
    fig.update_layout(**plotly_layout(
        height=360, bargap=0.06,
        title=dict(text="训练集电影流行度分布（对数横轴）· 青色 = 长尾，紫色 = 热门"),
        xaxis=dict(title="训练集交互次数", type="log"),
        yaxis=dict(title="电影数量"),
    ))
    return fig


def _tradeoff(df: pd.DataFrame) -> go.Figure:
    sub = df[(df["variant"] == "rerank") & df["alpha"].notna()].copy()
    fig = go.Figure()
    if sub.empty:
        return fig
    for model, g in sub.groupby("model"):
        if "test_recall@20" not in g or "test_tail_coverage@20" not in g:
            continue
        g = g.sort_values("alpha")
        fig.add_trace(go.Scatter(
            x=g["test_recall@20"], y=g["test_tail_coverage@20"],
            mode="lines+markers+text",
            text=[f"α={a:g}" for a in g["alpha"]], textposition="top center",
            name=ds.MODEL_LABELS.get(model.replace("+rerank", ""), model),
            line=dict(width=2), marker=dict(size=9),
        ))
    fig.update_layout(**plotly_layout(
        height=420,
        title=dict(text="准确率—长尾覆盖权衡（α 网格，测试集）"),
        xaxis=dict(title="命中率（前20）"),
        yaxis=dict(title="长尾覆盖率（前20）"),
    ))
    return fig


@st.fragment
def _objective_panel(df: pd.DataFrame) -> None:
    weight = st.slider("长尾覆盖权重", 0.0, 1.0, 0.25, 0.05, key="objective_weight")
    points = objective_points(df, weight)
    if points.empty:
        st.caption("暂无可用的验证集数据。")
        return
    winner = points.loc[points["objective"].idxmax()]
    label = ds.MODEL_LABELS.get(winner["model"], winner["model"])
    st.caption(f"已测配置最高分 · {label} · α={winner['alpha']:g} · J={winner['objective']:.3f}")
    st.plotly_chart(objective_chart(points), use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("J = (1 − w) × 归一化验证排名得分（前20） + w × 归一化验证长尾覆盖。"
               "指标统一缩放至 0–1。圆点为实测参数，连线只辅助阅读。")


def render() -> None:
    st.markdown("### 实验展示")

    stats = ds.dataset_stats()
    if stats:
        stat_row([
            (f"{stats['n_users']:,}", "用户"),
            (f"{stats['n_items']:,}", "电影"),
            (f"{stats['n_train']:,}", "训练交互"),
            (f"{stats['n_val']:,}", "验证目标"),
            (f"{stats['n_test']:,}", "测试目标"),
            (f"{stats['density']*100:.2f}%", "密度"),
        ])

    df = ds.metrics()
    trained = ds.trained_models()

    if df is None:
        empty_state(
            "暂无实验结果",
            "results/metrics.csv 尚未生成：请先完成训练，再运行 evaluation/evaluate.py",
        )
        st.markdown(
            f'<div class="mm-warn">已检测到权重：{", ".join(trained) if trained else "无"}。'
            "训练完成前本页不展示任何数字。</div>",
            unsafe_allow_html=True,
        )
        return

    note(
        "本页全部数字来自本地真实训练与评估（随机种子为 2024，未计算跨种子标准差）。"
        "所有模型共用同一测试集、同一评估方法、同一排除规则。"
    )

    missing = [m for m in ds.MODEL_ORDER if m not in trained and m != "popularity"]
    if missing:
        names = "、".join(ds.MODEL_LABELS.get(m, m) for m in missing)
        st.markdown(
            f'<div class="mm-warn" style="margin-top:10px">'
            f"<b>尚未训练完成：{names}</b>。这些模型没有任何权重，因此不出现在下方任何表格与图表中——"
            "不存在「已训练但未达预期」的结果被隐藏的情况，纯粹是没有结果。"
            "在补齐之前，不应把已有模型的结果表述为完整的模型对比。</div>",
            unsafe_allow_html=True,
        )

    base = _base_rows(df)
    st.caption(f"共 {len(df)} 行结果（含重排序网格），基础模型 {len(base)} 个")

    # ---------- 指标总表 ----------
    section("模型对比", "测试集 · 全目录排序 · 排除训练集和验证集已见电影")
    cols = ["label", "test_recall@10", "test_recall@20", "test_ndcg@10",
            "test_ndcg@20", "test_coverage@20", "test_tail_coverage@20",
            "test_avg_popularity@20", "train_time_sec", "best_epoch"]
    show = [c for c in cols if c in base.columns]
    table = base[show].rename(columns={
        "label": "模型", "train_time_sec": "训练耗时（秒）", "best_epoch": "最佳轮次",
        "test_recall@10": "命中率（前10）", "test_recall@20": "命中率（前20）",
        "test_ndcg@10": "排名得分（前10）", "test_ndcg@20": "排名得分（前20）",
        "test_coverage@20": "电影覆盖率（前20）", "test_tail_coverage@20": "长尾覆盖率（前20）",
        "test_avg_popularity@20": "平均流行度（前20）",
    })
    st.dataframe(
        table.style.format(precision=4, subset=[c for c in table.columns
                                                if table[c].dtype.kind == "f"]),
        use_container_width=True, hide_index=True,
    )

    # ---------- 准确率柱状图 ----------
    section("准确率指标", "命中率与排名得分")
    st.plotly_chart(_single_metric_bar(base, "test_ndcg@20"),
                    use_container_width=True, config={"displayModeBar": False})
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(_single_metric_bar(base, "test_recall@20"),
                        use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.plotly_chart(_single_metric_bar(base, "test_tail_coverage@20"),
                        use_container_width=True, config={"displayModeBar": False})

    section("优化目标曲线", "改变长尾覆盖的权重，查看哪个 α 在验证集上得分最高。")
    _objective_panel(df)

    # ---------- 重排序权衡 ----------
    section("流行度重排序权衡", "先取最多 100 部未看电影，再按流行度重排")
    fig = _tradeoff(df)
    if fig.data:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.caption("暂无可用的重排序结果")
    rr = df[df["variant"] == "rerank"]
    if not rr.empty:
        rrt = rr[["model", "alpha", "test_recall@20", "test_ndcg@20",
                  "test_tail_coverage@20", "test_avg_popularity@20"]].copy()
        rrt["model"] = rrt["model"].map(lambda m: ds.MODEL_LABELS.get(m.replace("+rerank", ""), m) + "（长尾重排）")
        st.dataframe(rrt.rename(columns={
            "model": "模型", "alpha": "α", "test_recall@20": "命中率（前20）",
            "test_ndcg@20": "排名得分（前20）", "test_tail_coverage@20": "长尾覆盖率（前20）",
            "test_avg_popularity@20": "平均流行度（前20）",
        }).style.format(precision=4), use_container_width=True, hide_index=True)

    section("类型兴趣分支消融", "比较不同 类型对齐权重 下的测试表现")
    ablation = ds.intent_ablation()
    if ablation is not None and not ablation.empty:
        displayed = {
            "setting": "类型对齐权重", "seed": "随机种子", "best_epoch": "最佳轮次",
            "test_recall@20": "测试命中率（前20）", "test_ndcg@20": "测试排名得分（前20）",
            "test_tail_coverage@20": "测试长尾覆盖率（前20）",
        }
        st.dataframe(
            ablation[list(displayed)].rename(columns=displayed).style.format(precision=5),
            use_container_width=True, hide_index=True,
        )
        missing = sorted({0.0, 0.01, 0.05, 0.2} - set(ablation["setting"]))
        if missing:
            st.caption("待完成 类型对齐权重：" + "、".join(f"{value:g}" for value in missing))
    else:
        st.caption("暂无类型兴趣分支消融结果")

    section("图传播层数消融", "完整 IG-XRec · 初始嵌入和损失权重相同 · 按验证排名得分（前20） 比较")
    depths = ds.depth_ablation()
    if depths is None or depths.empty:
        st.caption("暂无层数对照结果。")
    else:
        columns = {
            "layers": "图传播层数", "best_epoch": "最佳轮次", "epochs_run": "实际轮次",
            "val_ndcg@20": "验证排名得分（前20）", "test_recall@20": "测试命中率（前20）",
            "test_ndcg@20": "测试排名得分（前20）", "test_tail_coverage@20": "测试长尾覆盖率（前20）",
            "train_time_sec": "训练耗时（秒）",
        }
        ordered = depths.sort_values("layers")
        chart = go.Figure()
        for key, label, color in (
            ("val_ndcg@20", "验证排名得分", ACCENT),
            ("test_ndcg@20", "测试排名得分", PRIMARY),
        ):
            chart.add_bar(x=ordered["layers"].astype(str) + " 层", y=ordered[key],
                          name=label, marker_color=color,
                          hovertemplate="%{x}：%{y:.5f}<extra>%{fullData.name}</extra>")
        chart.update_layout(**plotly_layout(
            barmode="group", height=320, yaxis=dict(title="前20排名得分"),
        ))
        st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
        st.dataframe(ordered[list(columns)].rename(columns=columns).style.format(precision=5),
                     use_container_width=True, hide_index=True)
        missing = sorted({1, 2, 3} - set(ordered["layers"]))
        if missing:
            st.caption("待完成层数：" + "、".join(map(str, missing)))
        else:
            best = ordered.loc[ordered["val_ndcg@20"].idxmax()]
            st.caption(
                f"本次验证排序最佳：{int(best['layers'])} 层，"
                f"得分 {best['val_ndcg@20']:.5f}。模型对比页使用单个随机种子。"
            )

    # ---------- 训练曲线 ----------
    section("训练记录", "逐轮 训练损失与验证排名得分（前20）（真实日志）")
    log_models = [m for m in ds.MODEL_ORDER if m in trained]
    if log_models:
        pick = st.selectbox("选择模型", log_models, index=len(log_models) - 1,
                            format_func=lambda m: ds.MODEL_LABELS.get(m, m))
        log = ds.training_log(pick)
        if log is not None and len(log):
            st.plotly_chart(_training_curve(log, pick), use_container_width=True,
                            config={"displayModeBar": False})
            info = ds.run_info(pick)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("最佳轮次", f"{int(log['epoch'].iloc[-1]) if info is None else info.get('best_epoch')}")
            with c2:
                st.metric("平均每轮耗时", f"{log['epoch_time_sec'].mean():.1f} 秒")
            with c3:
                st.metric("总训练耗时", f"{log['epoch_time_sec'].sum()/60:.1f} 分钟")
            with c4:
                st.metric("训练总轮次", f"{len(log)}")
            with st.expander("查看逐轮 日志"):
                labels = {
                    "epoch": "轮次", "model": "模型", "seed": "随机种子",
                    "train_loss": "总损失", "loss_bpr": "排序损失",
                    "loss_cl": "对比损失", "loss_intent": "类型对齐损失",
                    "val_recall@20": "验证命中率（前20）", "val_ndcg@20": "验证排名得分（前20）",
                    "val_recall@10": "验证命中率（前10）", "val_ndcg@10": "验证排名得分（前10）",
                    "epoch_time_sec": "每轮耗时（秒）", "eval_time_sec": "评估耗时（秒）",
                }
                visible_log = log.copy()
                if "model" in visible_log:
                    visible_log["model"] = visible_log["model"].map(ds.MODEL_LABELS).fillna(visible_log["model"])
                st.dataframe(visible_log.rename(columns=labels), use_container_width=True, hide_index=True)
        else:
            st.caption("暂无该模型的训练日志")
    else:
        st.caption("暂无已完成训练的模型日志")

    # ---------- 流行度分布 ----------
    section("热门电影与长尾电影", "训练集流行度分布，长尾定义为 ≤ 80 分位")
    dist = ds.popularity_distribution()
    if dist is not None:
        st.plotly_chart(_pop_distribution(dist), use_container_width=True,
                        config={"displayModeBar": False})
        it = ds.items()
        if it is not None:
            pop = it["pop_train"].to_numpy()
            thr = float(np.percentile(pop, 80))
            tail_items = int((pop <= thr).sum())
            tail_inter = int(pop[pop <= thr].sum())
            stat_row([
                (f"{thr:.0f}", "长尾阈值（第 80 百分位）"),
                (f"{tail_items:,}", "长尾电影数"),
                (f"{tail_items/len(pop)*100:.1f}%", "长尾电影占比"),
                (f"{tail_inter/pop.sum()*100:.1f}%", "长尾交互占比"),
            ])
