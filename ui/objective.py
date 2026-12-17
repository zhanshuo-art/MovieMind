"""Visualization of an illustrative utility over the measured validation grid."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from services.data_service import MODEL_LABELS
from ui.theme import MODEL_COLORS, plotly_layout

ACCURACY = "ndcg@20"
COVERAGE = "tail_coverage@20"


def objective_points(metrics: pd.DataFrame, weight: float) -> pd.DataFrame:
    columns = ["model", "alpha", ACCURACY, COVERAGE]
    points = metrics.loc[metrics["model"] != "popularity", columns].dropna().copy()
    points["model"] = points["model"].str.replace("+rerank", "", regex=False)
    values = points[[ACCURACY, COVERAGE]]
    span = values.max() - values.min()
    scaled = (values - values.min()).div(span.replace(0, 1))
    points["objective"] = (1 - weight) * scaled[ACCURACY] + weight * scaled[COVERAGE]
    return points.sort_values("alpha")


def objective_chart(points: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for model, rows in points.groupby("model", sort=False):
        label = MODEL_LABELS.get(model, model)
        figure.add_scatter(
            x=rows["alpha"], y=rows["objective"], name=label, mode="lines+markers",
            line=dict(color=MODEL_COLORS.get(label), width=3 if model == "ig_xrec" else 2),
            marker=dict(size=8), customdata=rows[[ACCURACY, COVERAGE]].to_numpy(),
            hovertemplate=(
                "α = %{x:g}<br>J = %{y:.3f}<br>验证排名得分（前20） = %{customdata[0]:.5f}"
                "<br>验证长尾覆盖 = %{customdata[1]:.2%}<extra>%{fullData.name}</extra>"
            ),
        )
    figure.update_layout(**plotly_layout(
        height=390, xaxis=dict(title="重排序系数 α", tickmode="array", tickvals=[0, .05, .1, .2]),
        yaxis=dict(title="综合目标 J", range=[-.03, 1.03]),
        legend=dict(orientation="h", y=1.10),
    ))
    return figure
