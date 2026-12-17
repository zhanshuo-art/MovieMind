"""Shared recommendation model resources across Streamlit pages."""
import streamlit as st

from services import data_service as ds
from services.recommendation_service import RecommendationService


@st.cache_resource(show_spinner="正在加载推荐模型…", max_entries=4)
def _load(model_name: str, checkpoint_version: int, data_version: int):
    return RecommendationService.load(model_name)


def load_service(model_name: str) -> RecommendationService:
    checkpoint = ds.CKPT / f"{model_name}_{ds.DEFAULT_TAG}.pt"
    return _load(model_name, checkpoint.stat().st_mtime_ns,
                 (ds.PROCESSED / "data.npz").stat().st_mtime_ns)
