"""ML, business, and engagement metric computation for a single A/B variant."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_variant_metrics(df_var: pd.DataFrame) -> dict[str, Any]:
    """Compute ML (F1, PR-AUC, ROC-AUC, FPR/FNR), business, and engagement metrics."""
    y_true = df_var["actual_revenue"].astype(int).to_numpy()
    y_pred = df_var["prediction"].astype(int).to_numpy()
    y_prob = df_var["probability"].astype(float).to_numpy()
    profits = df_var["net_profit_usd"].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    targeted = int(tp + fp)
    actual_buyers = int(tp + fn)
    actual_non_buyers = int(tn + fp)
    fpr_type1 = float(fp / actual_non_buyers) if actual_non_buyers else 0.0
    fnr_type2 = float(fn / actual_buyers) if actual_buyers else 0.0

    page_vals: list[float] = []
    prod_pages: list[float] = []
    for raw_feat, pred_val in zip(df_var["input_features"], y_pred):
        if pred_val == 1 and isinstance(raw_feat, str):
            feat = json.loads(raw_feat)
            page_vals.append(float(feat.get("PageValues", 0.0)))
            prod_pages.append(float(feat.get("ProductRelated", 0.0)))

    latencies = df_var["latency_ms"].astype(float).to_numpy()
    thr = (
        float(df_var["decision_threshold"].iloc[0])
        if "decision_threshold" in df_var.columns
        else 0.50
    )
    return {
        "n_sessions": int(len(df_var)),
        "model_version": str(df_var["model_version"].iloc[0]),
        "model_stage": str(df_var["model_stage"].iloc[0]),
        "decision_threshold": round(thr, 4),
        "ml_metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
            "fpr_type1_error": round(fpr_type1, 4),
            "fnr_type2_error": round(fnr_type2, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "business_metrics": {
            "base_purchase_rate": round(float(y_true.mean()), 4),
            "targeted_sessions": targeted,
            "targeted_conversion_rate": round(float(tp / targeted) if targeted else 0.0, 4),
            "buyer_capture_rate": round(float(tp / actual_buyers) if actual_buyers else 0.0, 4),
            "avg_profit_per_session_usd": round(float(profits.mean()), 4),
            "profit_std_usd": round(float(profits.std(ddof=1)), 4),
            "profit_per_1000_sessions_usd": round(float(profits.mean() * 1000.0), 2),
            "total_profit_usd": round(float(profits.sum()), 2),
        },
        "engagement_metrics": {
            "avg_targeted_page_values": round(float(np.mean(page_vals)) if page_vals else 0.0, 2),
            "avg_targeted_product_pages": round(
                float(np.mean(prod_pages)) if prod_pages else 0.0, 2
            ),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3),
        },
    }
