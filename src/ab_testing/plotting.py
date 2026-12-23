"""Chart generation for PSI drift monitoring and online A/B test evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import DOCS_IMAGES_DIR, REPORTS_DIR  # noqa: E402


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
    """Generate ML metrics, ROC curves, confusion matrices, and incremental revenue charts."""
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
