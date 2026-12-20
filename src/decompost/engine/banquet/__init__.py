"""Vendored pure-PyTorch Banquet (Query-based Bandit) inference package."""
from .runner import (
    BANQUET_MODEL_ID,
    anchor_reference_slice,
    build_banquet_model,
    compute_spectral_prototype_mask,
    infer_banquet_chunked,
    normalize_query_loudness,
    prepare_query_audio,
    run_banquet_query_separation,
    spectral_prototype_extract,
)

__all__ = [
    "BANQUET_MODEL_ID",
    "anchor_reference_slice",
    "build_banquet_model",
    "compute_spectral_prototype_mask",
    "infer_banquet_chunked",
    "normalize_query_loudness",
    "prepare_query_audio",
    "run_banquet_query_separation",
    "spectral_prototype_extract",
]
