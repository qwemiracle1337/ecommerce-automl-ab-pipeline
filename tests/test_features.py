"""Unit tests for shared feature engineering and nominal categorical handling."""

from __future__ import annotations

import pandas as pd

from src.config import MODEL_CATEGORICAL_FEATURES, MODEL_FEATURE_COLUMNS
from src.features import prepare_model_frame


def test_prepare_model_frame_creates_engineered_features_and_casts_nominals():
    sample = pd.DataFrame(
        [
            {
                "Administrative": 2,
                "Administrative_Duration": 50.0,
                "Informational": 1,
                "Informational_Duration": 20.0,
                "ProductRelated": 25,
                "ProductRelated_Duration": 1000.0,
                "BounceRates": 0.01,
                "ExitRates": 0.04,
                "PageValues": 15.5,
                "SpecialDay": 0.0,
                "OperatingSystems": 2,
                "Browser": 2,
                "Region": 1,
                "TrafficType": 3,
                "Weekend": 0,
                "VisitorType": "Returning_Visitor",
            },
            {
                "Administrative": 0,
                "Administrative_Duration": 0.0,
                "Informational": 0,
                "Informational_Duration": 0.0,
                "ProductRelated": 1,
                "ProductRelated_Duration": 0.0,
                "BounceRates": 0.2,
                "ExitRates": 0.2,
                "PageValues": 0.0,
                "SpecialDay": 0.8,
                "OperatingSystems": 3,
                "Browser": 1,
                "Region": 4,
                "TrafficType": 13,
                "Weekend": 1,
                "VisitorType": "New_Visitor",
            },
        ]
    )

    out = prepare_model_frame(sample)
    assert list(out.columns) == MODEL_FEATURE_COLUMNS
    assert int(out.isna().sum().sum()) == 0
    assert list(out["has_page_values"]) == [1, 0]
    assert out["log_page_values"].iloc[0] > 0.0
    assert out["log_page_values"].iloc[1] == 0.0
    assert out["total_pages"].iloc[0] == 28.0
    for col in MODEL_CATEGORICAL_FEATURES:
        assert pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object
