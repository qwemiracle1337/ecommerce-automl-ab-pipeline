"""Unit tests for A/B statistical significance and promotion decision logic."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.ab_testing.stats import evaluate_ab_dataframe


def test_ab_analysis_promotes_significantly_better_model():
    rng = np.random.default_rng(42)
    n = 1200
    rows = []
    for i in range(n):
        variant = "A" if i % 2 == 0 else "B"
        actual = int(rng.random() < 0.25)
        if variant == "A":
            pred = int(actual == 1 and rng.random() < 0.30)
            prob = 0.65 if pred else 0.15
            thr = 0.50
        else:
            pred = int(actual == 1 and rng.random() < 0.70)
            prob = 0.85 if pred else 0.10
            thr = 0.30

        profit = 5.25 if (pred == 1 and actual == 1) else (-1.50 if pred == 1 else 0.0)
        rows.append(
            {
                "request_id": f"req_{i}",
                "model_variant": variant,
                "model_stage": "Production" if variant == "A" else "Staging",
                "model_version": "1" if variant == "A" else "2",
                "decision_threshold": thr,
                "prediction": pred,
                "probability": prob,
                "latency_ms": 8.5,
                "actual_revenue": actual,
                "net_profit_usd": profit,
                "input_features": json.dumps({"PageValues": 12.0, "ProductRelated": 30}),
            }
        )

    df = pd.DataFrame(rows)
    report = evaluate_ab_dataframe(df, alpha=0.05)

    assert (
        report["variant_b"]["ml_metrics"]["f1_score"]
        > report["variant_a"]["ml_metrics"]["f1_score"]
    )
    assert report["variant_b"]["ml_metrics"]["pr_auc"] > report["variant_a"]["ml_metrics"]["pr_auc"]
    assert (
        report["variant_b"]["ml_metrics"]["fnr_type2_error"]
        < report["variant_a"]["ml_metrics"]["fnr_type2_error"]
    )
    assert report["statistical_tests"]["error_control"]["observed_power_1_minus_beta"] > 0.80
    assert report["statistical_tests"]["srm_check_phase2_50_50"]["srm_ok"] is True
    assert (
        report["statistical_tests"]["welch_ttest_revenue_impact"]["significant_bonferroni"] is True
    )
    assert report["statistical_tests"]["chi_square_buyer_capture"]["significant_bonferroni"] is True
    assert report["decision"]["promote_b_to_production"] is True
