"""Register PyCaret best model in MLflow Model Registry and transition to Staging."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from src.config import (
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    REPORTS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MIN_STAGING_F1 = 0.50
MIN_STAGING_AUC = 0.75


def register_candidate_to_staging(
    automl_meta_path: Path | None = None,
    min_f1: float = MIN_STAGING_F1,
    min_auc: float = MIN_STAGING_AUC,
) -> dict[str, Any]:
    """Register the latest PyCaret candidate run in MLflow Model Registry -> Staging."""
    meta_path = automl_meta_path or (REPORTS_DIR / "automl_result.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"AutoML metadata not found at {meta_path}")

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    cv_f1 = float(meta["cv_metrics"].get("oof_f1_tuned", meta["cv_metrics"]["cv_f1"]))
    cv_auc = float(meta["cv_metrics"]["cv_auc"])
    threshold = float(meta.get("decision_threshold", 0.50))

    if cv_f1 < min_f1 or cv_auc < min_auc:
        raise ValueError(
            f"Candidate failed Staging quality gate: CV F1={cv_f1:.4f} (< {min_f1}) "
            f"or CV AUC={cv_auc:.4f} (< {min_auc})"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    mv = mlflow.register_model(
        model_uri=meta["model_uri"],
        name=MLFLOW_REGISTERED_MODEL_NAME,
    )
    client.set_model_version_tag(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        version=mv.version,
        key="decision_threshold",
        value=f"{threshold:.4f}",
    )
    client.update_model_version(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        version=mv.version,
        description=(
            f"PyCaret AutoML candidate ({meta['best_model_name']}, OOF thr={threshold:.2f}) "
            f"trained after seasonal drift. Tuned OOF F1={cv_f1:.4f}, CV AUC={cv_auc:.4f}."
        ),
    )
    client.transition_model_version_stage(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        version=mv.version,
        stage="Staging",
        archive_existing_versions=True,
    )
    client.set_registered_model_alias(MLFLOW_REGISTERED_MODEL_NAME, "staging", mv.version)

    reg_info = {
        "model_name": MLFLOW_REGISTERED_MODEL_NAME,
        "version": str(mv.version),
        "stage": "Staging",
        "decision_threshold": threshold,
        "best_model_name": meta["best_model_name"],
        "run_id": meta["candidate_run_id"],
        "cv_metrics": meta["cv_metrics"],
    }
    with open(REPORTS_DIR / "registered_staging_model.json", "w", encoding="utf-8") as f:
        json.dump(reg_info, f, indent=2, ensure_ascii=False)

    logger.info(
        "Registered %s v%s (%s, thr=%.2f) -> Staging (OOF F1=%.4f, CV AUC=%.4f)",
        MLFLOW_REGISTERED_MODEL_NAME,
        mv.version,
        meta["best_model_name"],
        threshold,
        cv_f1,
        cv_auc,
    )
    return reg_info


if __name__ == "__main__":
    register_candidate_to_staging()
