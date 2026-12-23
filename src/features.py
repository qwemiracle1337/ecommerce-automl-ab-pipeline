"""Shared deterministic feature engineering and preprocessing (zero train/serve skew)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    MODEL_CATEGORICAL_FEATURES,
    MODEL_FEATURE_COLUMNS,
    MODEL_NUMERIC_FEATURES,
    RAW_CATEGORICAL_FEATURES,
)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain & distribution-aware features deterministically row-by-row.

    Designed strictly from EDA findings:
      - `has_page_values`: captures the 77.6% zero-inflation cliff in PageValues
        (3.9% conversion when 0 vs 56.3% when > 0).
      - `log_*`: compresses severe right-skewness (skew 5.6-7.5) in durations and PageValues.
      - `total_pages`, `total_duration`, `product_page_share`, `avg_time_per_product_page`,
        `bounce_to_exit_ratio`: decorrelate collinear browsing metrics (r = 0.86-0.91).
      - Nominal integer IDs (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) are cast
        to string so downstream encoders always treat them as categorical, never ordinal.
    """
    out = df.copy()
    out["Weekend"] = out["Weekend"].astype(int)

    out["has_page_values"] = (out["PageValues"] > 0).astype(int)
    out["log_page_values"] = np.log1p(np.clip(out["PageValues"].astype(float), 0.0, None))
    out["log_product_duration"] = np.log1p(
        np.clip(out["ProductRelated_Duration"].astype(float), 0.0, None)
    )
    out["log_admin_duration"] = np.log1p(
        np.clip(out["Administrative_Duration"].astype(float), 0.0, None)
    )
    out["log_info_duration"] = np.log1p(
        np.clip(out["Informational_Duration"].astype(float), 0.0, None)
    )

    out["total_pages"] = (
        out["Administrative"].astype(float)
        + out["Informational"].astype(float)
        + out["ProductRelated"].astype(float)
    )
    out["total_duration"] = (
        out["Administrative_Duration"].astype(float)
        + out["Informational_Duration"].astype(float)
        + out["ProductRelated_Duration"].astype(float)
    )
    out["product_page_share"] = out["ProductRelated"].astype(float) / (out["total_pages"] + 1.0)
    out["avg_time_per_product_page"] = out["ProductRelated_Duration"].astype(float) / (
        out["ProductRelated"].astype(float) + 1.0
    )
    out["bounce_to_exit_ratio"] = out["BounceRates"].astype(float) / (
        out["ExitRates"].astype(float) + 1e-4
    )

    for col in RAW_CATEGORICAL_FEATURES:
        out[col] = out[col].astype(str)

    return out


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with StandardScaler + OneHotEncoder."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), MODEL_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), MODEL_CATEGORICAL_FEATURES),
        ]
    )


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return engineered feature matrix in canonical column order."""
    enriched = add_engineered_features(df)
    return enriched[MODEL_FEATURE_COLUMNS]
