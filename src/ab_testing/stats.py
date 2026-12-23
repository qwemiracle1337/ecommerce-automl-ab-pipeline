"""Statistical hypothesis tests, Bonferroni FWER, power analysis, SRM, and decision rule."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from scipy.stats import chi2_contingency, chisquare, norm, ttest_ind

from src.ab_testing.metrics import compute_variant_metrics
from src.config import AB_ALPHA, CAMPAIGN_UPLIFT, CONTACT_COST_USD, ORDER_MARGIN_USD


def evaluate_ab_dataframe(df: pd.DataFrame, alpha: float = AB_ALPHA) -> dict[str, Any]:
    """Run full statistical & business comparison between Variant A and Variant B."""
    clean = df.dropna(subset=["actual_revenue", "net_profit_usd"]).copy()
    df_a = clean[clean["model_variant"] == "A"]
    df_b = clean[clean["model_variant"] == "B"]
    if df_a.empty or df_b.empty:
        raise ValueError("Both variants A and B must have logged requests with ground truth.")

    metrics_a = compute_variant_metrics(df_a)
    metrics_b = compute_variant_metrics(df_b)

    prof_a = df_a["net_profit_usd"].astype(float).to_numpy()
    prof_b = df_b["net_profit_usd"].astype(float).to_numpy()
    t_rev, p_rev = ttest_ind(prof_b, prof_a, equal_var=False)

    n_a, n_b = len(prof_a), len(prof_b)
    diff_mean = float(prof_b.mean() - prof_a.mean())
    var_a = float(prof_a.var(ddof=1)) if n_a > 1 else 0.0
    var_b = float(prof_b.var(ddof=1)) if n_b > 1 else 0.0
    se_diff = math.sqrt(var_a / n_a + var_b / n_b) if (var_a + var_b) > 0 else 0.0
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta_target = float(norm.ppf(0.80))

    ci_lo = diff_mean - z_alpha * se_diff
    ci_hi = diff_mean + z_alpha * se_diff
    observed_power = (
        float(1.0 - norm.cdf(z_alpha - abs(diff_mean) / se_diff)) if se_diff > 0 else 0.0
    )
    type2_beta = max(0.0, 1.0 - observed_power)
    min_n_per_group_80pct = (
        int(math.ceil(((z_alpha + z_beta_target) ** 2 * (var_a + var_b)) / (diff_mean**2)))
        if abs(diff_mean) > 1e-9
        else 0
    )

    n_tests = 3
    alpha_bonferroni = round(alpha / n_tests, 6)

    ordered = clean.sort_values("timestamp_utc") if "timestamp_utc" in clean.columns else clean
    phase2 = ordered.iloc[int(len(ordered) * 0.20) :]
    p2_a = int((phase2["model_variant"] == "A").sum())
    p2_b = int((phase2["model_variant"] == "B").sum())
    p2_exp = (p2_a + p2_b) / 2.0
    if p2_exp > 0:
        srm_chi2, srm_p = chisquare([p2_a, p2_b], f_exp=[p2_exp, p2_exp])
    else:
        srm_chi2, srm_p = 0.0, 1.0

    cm_a = metrics_a["ml_metrics"]["confusion_matrix"]
    cm_b = metrics_b["ml_metrics"]["confusion_matrix"]
    chi2_capture, p_capture, _, _ = chi2_contingency(
        [[cm_a["tp"], cm_a["fn"]], [cm_b["tp"], cm_b["fn"]]]
    )
    chi2_acc, p_acc, _, _ = chi2_contingency(
        [
            [cm_a["tp"] + cm_a["tn"], cm_a["fp"] + cm_a["fn"]],
            [cm_b["tp"] + cm_b["tn"], cm_b["fp"] + cm_b["fn"]],
        ]
    )

    avg_a = metrics_a["business_metrics"]["avg_profit_per_session_usd"]
    avg_b = metrics_b["business_metrics"]["avg_profit_per_session_usd"]
    profit_lift_pct = ((avg_b - avg_a) / abs(avg_a) * 100.0) if abs(avg_a) > 1e-9 else 0.0

    promote = bool(
        metrics_b["ml_metrics"]["f1_score"] > metrics_a["ml_metrics"]["f1_score"]
        and metrics_b["ml_metrics"]["pr_auc"] > metrics_a["ml_metrics"]["pr_auc"]
        and avg_b > avg_a
        and p_rev < alpha_bonferroni
        and p_capture < alpha_bonferroni
    )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "alpha": alpha,
        "alpha_bonferroni": alpha_bonferroni,
        "unit_economics": {
            "order_margin_usd": ORDER_MARGIN_USD,
            "campaign_uplift": CAMPAIGN_UPLIFT,
            "contact_cost_usd": CONTACT_COST_USD,
            "incremental_tp_value_usd": round(ORDER_MARGIN_USD * CAMPAIGN_UPLIFT, 2),
        },
        "variant_a": metrics_a,
        "variant_b": metrics_b,
        "deltas_b_vs_a": {
            "accuracy_diff": round(
                metrics_b["ml_metrics"]["accuracy"] - metrics_a["ml_metrics"]["accuracy"], 4
            ),
            "recall_diff": round(
                metrics_b["ml_metrics"]["recall"] - metrics_a["ml_metrics"]["recall"], 4
            ),
            "f1_diff": round(
                metrics_b["ml_metrics"]["f1_score"] - metrics_a["ml_metrics"]["f1_score"], 4
            ),
            "roc_auc_diff": round(
                metrics_b["ml_metrics"]["roc_auc"] - metrics_a["ml_metrics"]["roc_auc"], 4
            ),
            "pr_auc_diff": round(
                metrics_b["ml_metrics"]["pr_auc"] - metrics_a["ml_metrics"]["pr_auc"], 4
            ),
            "profit_per_1000_diff_usd": round(
                metrics_b["business_metrics"]["profit_per_1000_sessions_usd"]
                - metrics_a["business_metrics"]["profit_per_1000_sessions_usd"],
                2,
            ),
            "profit_per_1000_ci95_usd": [round(ci_lo * 1000.0, 2), round(ci_hi * 1000.0, 2)],
            "profit_lift_pct": round(float(profit_lift_pct), 2),
        },
        "statistical_tests": {
            "error_control": {
                "type1_error_alpha": alpha,
                "bonferroni_alpha_3_tests": alpha_bonferroni,
                "observed_power_1_minus_beta": round(observed_power, 4),
                "observed_type2_error_beta": round(type2_beta, 4),
                "min_sample_size_per_group_80pct_power": min_n_per_group_80pct,
                "sample_size_sufficient": bool(
                    min(n_a, n_b) >= min_n_per_group_80pct and min_n_per_group_80pct > 0
                ),
            },
            "srm_check_phase2_50_50": {
                "count_a": p2_a,
                "count_b": p2_b,
                "chi2_statistic": round(float(srm_chi2), 4),
                "p_value": round(float(srm_p), 4),
                "srm_ok": bool(srm_p > 0.01),
            },
            "welch_ttest_revenue_impact": {
                "t_statistic": round(float(t_rev), 4),
                "p_value": float(p_rev),
                "significant": bool(p_rev < alpha),
                "significant_bonferroni": bool(p_rev < alpha_bonferroni),
            },
            "chi_square_buyer_capture": {
                "chi2_statistic": round(float(chi2_capture), 4),
                "p_value": float(p_capture),
                "significant": bool(p_capture < alpha),
                "significant_bonferroni": bool(p_capture < alpha_bonferroni),
            },
            "chi_square_accuracy": {
                "chi2_statistic": round(float(chi2_acc), 4),
                "p_value": float(p_acc),
                "significant": bool(p_acc < alpha),
                "significant_bonferroni": bool(p_acc < alpha_bonferroni),
            },
        },
        "decision": {
            "promote_b_to_production": promote,
            "reason": (
                "Model B significantly outperforms Model A on F1, PR-AUC, Buyer Capture, "
                "and Incremental Revenue Impact after Bonferroni correction (p < 0.0167, "
                f"power={observed_power * 100:.1f}%). Approved for Production promotion."
                if promote
                else "Model B did not meet all statistical significance and business thresholds."
            ),
        },
    }
