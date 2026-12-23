"""Data drift detection using Population Stability Index (PSI) and KS-test."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import (
    DRIFT_MONITORED_FEATURES,
    DRIFT_TRAIN_BATCH_PATH,
    KS_ALPHA,
    NO_DRIFT_BATCH_PATH,
    PSI_THRESHOLD,
    REFERENCE_TRAIN_PATH,
    REPORTS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bins.

    Standard interpretation:
      - PSI < 0.10: no significant distribution shift
      - 0.10 <= PSI <= 0.20: moderate shift (monitor closely)
      - PSI > 0.20: significant drift (trigger model retraining)
    """
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)

    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]

    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.unique(np.quantile(exp_arr, np.linspace(0.0, 1.0, bins + 1)))
    if len(quantiles) < 3:
        # Handle heavily zero-inflated features (e.g. SpecialDay) via value proportions
        unique_vals = np.union1d(np.unique(exp_arr), np.unique(act_arr))
        exp_props = np.array([(exp_arr == v).mean() for v in unique_vals])
        act_props = np.array([(act_arr == v).mean() for v in unique_vals])
    else:
        edges = quantiles.copy()
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_props = np.histogram(exp_arr, bins=edges)[0] / len(exp_arr)
        act_props = np.histogram(act_arr, bins=edges)[0] / len(act_arr)

    exp_props = np.clip(exp_props, eps, None)
    act_props = np.clip(act_props, eps, None)
    return float(np.sum((act_props - exp_props) * np.log(act_props / exp_props)))


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
    psi_threshold: float = PSI_THRESHOLD,
    ks_alpha: float = KS_ALPHA,
) -> dict[str, Any]:
    """Evaluate PSI and two-sample KS-test across monitored numeric features."""
    monitored = features or DRIFT_MONITORED_FEATURES
    feature_metrics: dict[str, dict[str, Any]] = {}
    drifted_by_psi: list[str] = []
    drifted_by_ks: list[str] = []

    for col in monitored:
        psi_val = compute_psi(reference_df[col], current_df[col])
        ks_stat, ks_p = ks_2samp(reference_df[col], current_df[col])
        ref_mean = float(reference_df[col].mean())
        cur_mean = float(current_df[col].mean())
        mean_shift_pct = (
            float((cur_mean - ref_mean) / abs(ref_mean) * 100.0) if abs(ref_mean) > 1e-9 else 0.0
        )

        psi_drift = psi_val > psi_threshold
        ks_drift = bool(ks_p < ks_alpha)
        if psi_drift:
            drifted_by_psi.append(col)
        if ks_drift:
            drifted_by_ks.append(col)

        feature_metrics[col] = {
            "psi": round(psi_val, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_p),
            "ref_mean": round(ref_mean, 4),
            "cur_mean": round(cur_mean, 4),
            "mean_shift_pct": round(mean_shift_pct, 2),
            "psi_drift_detected": psi_drift,
            "ks_drift_detected": ks_drift,
        }

    max_psi = max((m["psi"] for m in feature_metrics.values()), default=0.0)
    mean_psi = float(np.mean([m["psi"] for m in feature_metrics.values()]))
    drift_detected = bool(max_psi > psi_threshold)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "psi_threshold": psi_threshold,
        "ks_alpha": ks_alpha,
        "max_psi": round(max_psi, 4),
        "mean_psi": round(mean_psi, 4),
        "drift_detected": drift_detected,
        "drifted_features_psi": drifted_by_psi,
        "drifted_features_ks": drifted_by_ks,
        "features": feature_metrics,
    }


def run_drift_check(
    reference_path: Path = REFERENCE_TRAIN_PATH,
    current_path: Path = DRIFT_TRAIN_BATCH_PATH,
    output_path: Path | None = None,
    psi_threshold: float = PSI_THRESHOLD,
) -> dict[str, Any]:
    """Load CSV batches, compute drift report, and save JSON artifact."""
    ref_df = pd.read_csv(reference_path)
    cur_df = pd.read_csv(current_path)
    report = evaluate_drift(ref_df, cur_df, psi_threshold=psi_threshold)
    report["reference_file"] = str(reference_path)
    report["current_file"] = str(current_path)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = output_path or (REPORTS_DIR / "drift_report_latest.json")
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(
        "Drift check complete (%s): max_psi=%.4f (threshold=%.2f) -> drift_detected=%s",
        current_path.name,
        report["max_psi"],
        psi_threshold,
        report["drift_detected"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PSI + KS-test data drift check.")
    parser.add_argument(
        "--mode",
        choices=["drift", "no_drift"],
        default="drift",
        help="Which prepared batch to compare against reference_train.csv",
    )
    parser.add_argument("--threshold", type=float, default=PSI_THRESHOLD)
    args = parser.parse_args()

    cur_path = DRIFT_TRAIN_BATCH_PATH if args.mode == "drift" else NO_DRIFT_BATCH_PATH
    out_path = REPORTS_DIR / f"drift_report_{args.mode}.json"
    report = run_drift_check(
        reference_path=REFERENCE_TRAIN_PATH,
        current_path=cur_path,
        output_path=out_path,
        psi_threshold=args.threshold,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
