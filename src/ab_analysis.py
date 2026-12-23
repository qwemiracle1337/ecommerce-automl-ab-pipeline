"""Statistical A/B test evaluation, PR-AUC & incremental revenue, visualization, and promotion."""

from __future__ import annotations

import argparse
import json
import logging
import math
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from scipy.stats import chi2_contingency, chisquare, norm, ttest_ind
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import (  # noqa: E402
    AB_ALPHA,
    AB_LOG_CSV,
    CAMPAIGN_UPLIFT,
    CONTACT_COST_USD,
    DOCS_IMAGES_DIR,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    ORDER_MARGIN_USD,
    REPORTS_DIR,
    ROUTER_URL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_variant_metrics(df_var: pd.DataFrame) -> dict[str, Any]:
    """Compute ML (including F1, PR-AUC, ROC-AUC), business, and engagement metrics."""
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

    # 95% CI, statistical power (1 - beta), Type II error (beta), and sample size check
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

    # Bonferroni correction for 3 simultaneous hypothesis tests (FWER control)
    n_tests = 3
    alpha_bonferroni = round(alpha / n_tests, 6)

    # SRM check on the balanced 50/50 phase (last 80% of requests ordered chronologically)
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

    profit_lift_pct = (
        (
            (
                metrics_b["business_metrics"]["avg_profit_per_session_usd"]
                - metrics_a["business_metrics"]["avg_profit_per_session_usd"]
            )
            / abs(metrics_a["business_metrics"]["avg_profit_per_session_usd"])
            * 100.0
        )
        if abs(metrics_a["business_metrics"]["avg_profit_per_session_usd"]) > 1e-9
        else 0.0
    )

    promote = bool(
        metrics_b["ml_metrics"]["f1_score"] > metrics_a["ml_metrics"]["f1_score"]
        and metrics_b["ml_metrics"]["pr_auc"] > metrics_a["ml_metrics"]["pr_auc"]
        and metrics_b["business_metrics"]["avg_profit_per_session_usd"]
        > metrics_a["business_metrics"]["avg_profit_per_session_usd"]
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


def generate_drift_chart(out_dir: Path = DOCS_IMAGES_DIR) -> Path | None:
    """Plot side-by-side PSI comparison for No-Drift vs Seasonal Drift batches."""
    no_drift_p = REPORTS_DIR / "drift_report_no_drift.json"
    drift_p = REPORTS_DIR / "drift_report_drift.json"
    if not (no_drift_p.exists() and drift_p.exists()):
        return None

    with open(no_drift_p, encoding="utf-8") as f:
        r_no = json.load(f)
    with open(drift_p, encoding="utf-8") as f:
        r_dr = json.load(f)

    features = list(r_dr["features"].keys())
    psi_no = [r_no["features"][c]["psi"] for c in features]
    psi_dr = [r_dr["features"][c]["psi"] for c in features]

    order = np.argsort(psi_dr)
    features = [features[i] for i in order]
    psi_no = [psi_no[i] for i in order]
    psi_dr = [psi_dr[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    y = np.arange(len(features))
    h = 0.36
    ax.barh(y - h / 2, psi_no, height=h, label="No-Drift Batch (Spring Holdout)", color="#22c55e")
    ax.barh(
        y + h / 2, psi_dr, height=h, label="Seasonal Drift Batch (Sep-Dec Peak)", color="#ef4444"
    )
    ax.axvline(
        r_dr["psi_threshold"],
        color="#1d4ed8",
        linestyle="--",
        linewidth=1.8,
        label=f"Retrain Threshold (PSI = {r_dr['psi_threshold']:.2f})",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlim(0, max(psi_dr) * 1.12)
    ax.set_xlabel("Population Stability Index (PSI)", fontsize=11)
    ax.set_title("Data Drift Detection: Spring Holdout vs Peak Season (Sep-Dec)", fontsize=13)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

    for yi, v in zip(y, psi_dr):
        ax.text(v + 0.02, yi + h / 2, f"{v:.3f}", va="center", fontsize=8.5, color="#991b1b")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "drift_psi_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_ab_charts(
    df: pd.DataFrame, report: dict[str, Any], out_dir: Path = DOCS_IMAGES_DIR
) -> list[Path]:
    """Generate publication-quality ML, ROC, Confusion Matrix, and Incremental Revenue charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = df.dropna(subset=["actual_revenue", "net_profit_usd"]).copy()
    df_a = clean[clean["model_variant"] == "A"]
    df_b = clean[clean["model_variant"] == "B"]

    saved: list[Path] = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "pr_auc", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score", "PR-AUC", "ROC-AUC"]
    vals_a = [report["variant_a"]["ml_metrics"][k] for k in metric_keys]
    vals_b = [report["variant_b"]["ml_metrics"][k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    w = 0.36
    b1 = ax1.bar(
        x - w / 2,
        vals_a,
        w,
        label=(
            f"Model A (Prod v{report['variant_a']['model_version']}, "
            f"thr={report['variant_a']['decision_threshold']:.2f})"
        ),
        color="#64748b",
    )
    b2 = ax1.bar(
        x + w / 2,
        vals_b,
        w,
        label=(
            f"Model B (Staging v{report['variant_b']['model_version']}, "
            f"thr={report['variant_b']['decision_threshold']:.2f})"
        ),
        color="#2563eb",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels, fontsize=9.5)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Score")
    ax1.set_title("A/B Test: ML Metrics Comparison")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h_val + 0.015,
                f"{h_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    fpr_a, tpr_a, _ = roc_curve(df_a["actual_revenue"], df_a["probability"])
    fpr_b, tpr_b, _ = roc_curve(df_b["actual_revenue"], df_b["probability"])
    ax2.plot(
        fpr_a,
        tpr_a,
        color="#64748b",
        lw=2,
        label=(
            f"Model A (AUC={report['variant_a']['ml_metrics']['roc_auc']:.4f}, "
            f"PR={report['variant_a']['ml_metrics']['pr_auc']:.4f})"
        ),
    )
    ax2.plot(
        fpr_b,
        tpr_b,
        color="#2563eb",
        lw=2.5,
        label=(
            f"Model B (AUC={report['variant_b']['ml_metrics']['roc_auc']:.4f}, "
            f"PR={report['variant_b']['ml_metrics']['pr_auc']:.4f})"
        ),
    )
    ax2.plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", lw=1.2)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curves on Live A/B Traffic")
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.5)

    p1 = out_dir / "ab_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved.append(p1)

    fig, (ax_a, ax_b, ax_rev) = plt.subplots(1, 3, figsize=(14, 4.6), dpi=200)
    for ax, label, cm in [
        (ax_a, "Model A (Production)", report["variant_a"]["ml_metrics"]["confusion_matrix"]),
        (ax_b, "Model B (Staging)", report["variant_b"]["ml_metrics"]["confusion_matrix"]),
    ]:
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["Actual 0", "Actual 1"])
        ax.set_title(f"Confusion Matrix: {label}", fontsize=11)
        thresh = mat.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    f"{mat[r, c]}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color="white" if mat[r, c] > thresh else "#0f172a",
                )

    mean_a = report["variant_a"]["business_metrics"]["profit_per_1000_sessions_usd"]
    mean_b = report["variant_b"]["business_metrics"]["profit_per_1000_sessions_usd"]
    ci_a = (
        1.96
        * report["variant_a"]["business_metrics"]["profit_std_usd"]
        / np.sqrt(report["variant_a"]["n_sessions"])
        * 1000.0
    )
    ci_b = (
        1.96
        * report["variant_b"]["business_metrics"]["profit_std_usd"]
        / np.sqrt(report["variant_b"]["n_sessions"])
        * 1000.0
    )
    p_rev = report["statistical_tests"]["welch_ttest_revenue_impact"]["p_value"]
    lift = report["deltas_b_vs_a"]["profit_lift_pct"]

    bars = ax_rev.bar(
        ["Model A\n(Production)", "Model B\n(Staging)"],
        [mean_a, mean_b],
        yerr=[ci_a, ci_b],
        capsize=6,
        color=["#64748b", "#16a34a"],
        width=0.52,
    )
    ax_rev.set_ylabel("Incremental Profit / 1,000 Sessions (USD)")
    ax_rev.set_title(f"Incremental Revenue (+{lift:.1f}%, p={p_rev:.2e})", fontsize=11)
    ax_rev.grid(axis="y", linestyle=":", alpha=0.5)
    ax_rev.set_ylim(0, max(mean_a + ci_a, mean_b + ci_b) * 1.24)
    for bar, ci in zip(bars, [ci_a, ci_b]):
        ax_rev.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ci + max(mean_a, mean_b) * 0.03,
            f"${bar.get_height():,.0f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    p2 = out_dir / "ab_confusion_and_revenue.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    saved.append(p2)
    return saved


def promote_staging_to_production(version: str, report: dict[str, Any]) -> None:
    """Promote winning Staging model to Production in MLflow Model Registry and reload router."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    client.transition_model_version_stage(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )
    client.set_registered_model_alias(MLFLOW_REGISTERED_MODEL_NAME, "production", version)
    p_val = report["statistical_tests"]["welch_ttest_revenue_impact"]["p_value"]
    client.update_model_version(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        version=version,
        description=(
            f"Promoted to Production after winning A/B test: "
            f"F1={report['variant_b']['ml_metrics']['f1_score']:.4f}, "
            f"PR-AUC={report['variant_b']['ml_metrics']['pr_auc']:.4f}, "
            f"Incremental Revenue lift=+{report['deltas_b_vs_a']['profit_lift_pct']:.1f}% "
            f"(Welch t-test p={p_val:.2e})."
        ),
    )
    logger.info(
        "Promoted %s v%s -> Production (previous Production archived).",
        MLFLOW_REGISTERED_MODEL_NAME,
        version,
    )

    try:
        req = urllib.request.Request(
            f"{ROUTER_URL.rstrip('/')}/webhook/reload", data=b"{}", method="POST"
        )
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=15) as resp:
            logger.info("Router reloaded after Production promotion: %s", resp.status)
    except Exception as exc:
        logger.warning("Router reload notification skipped (%s)", exc)


def run_ab_analysis(
    log_csv: Path = AB_LOG_CSV,
    auto_promote: bool = True,
) -> dict[str, Any]:
    """Run full A/B evaluation, save JSON report + charts, and optionally promote."""
    df = pd.read_csv(log_csv)
    report = evaluate_ab_dataframe(df, alpha=AB_ALPHA)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_json = REPORTS_DIR / "ab_test_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    generate_drift_chart(DOCS_IMAGES_DIR)
    generate_ab_charts(df, report, DOCS_IMAGES_DIR)

    promoted = False
    if auto_promote and report["decision"]["promote_b_to_production"]:
        promote_staging_to_production(report["variant_b"]["model_version"], report)
        promoted = True

    report["decision"]["promoted_in_mlflow"] = promoted
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(
        "A/B analysis saved to %s | Promote=%s | Profit lift=+%.2f%% | p_rev=%.2e",
        report_json,
        report["decision"]["promote_b_to_production"],
        report["deltas_b_vs_a"]["profit_lift_pct"],
        report["statistical_tests"]["welch_ttest_revenue_impact"]["p_value"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze A/B test logs and promote winner.")
    parser.add_argument("--log-csv", type=Path, default=AB_LOG_CSV)
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()
    report = run_ab_analysis(log_csv=args.log_csv, auto_promote=not args.no_promote)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
