"""Train baseline Model A on Spring data and register as Production in MLflow Registry."""

from __future__ import annotations

import json
import logging

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    NO_DRIFT_BATCH_PATH,
    RANDOM_SEED,
    REFERENCE_TRAIN_PATH,
    REPORTS_DIR,
    TARGET_COL,
)
from src.data_prep import prepare_seasonal_splits
from src.features import build_preprocessor, prepare_model_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASELINE_THRESHOLD = 0.50


def build_baseline_pipeline() -> Pipeline:
    """Create baseline Spring LogisticRegression pipeline with shared feature preprocessing."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )


def train_and_register_baseline() -> dict[str, object]:
    """Train Model A on Spring reference data and promote it to Production in MLflow."""
    prepare_seasonal_splits()

    train_df = pd.read_csv(REFERENCE_TRAIN_PATH)
    val_df = pd.read_csv(NO_DRIFT_BATCH_PATH)

    X_train = prepare_model_frame(train_df)
    y_train = train_df[TARGET_COL].astype(int)
    X_val = prepare_model_frame(val_df)
    y_val = val_df[TARGET_COL].astype(int)

    model = build_baseline_pipeline()
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_val)[:, 1]
    preds = (probs >= BASELINE_THRESHOLD).astype(int)
    metrics = {
        "val_accuracy": round(float(accuracy_score(y_val, preds)), 4),
        "val_precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
        "val_recall": round(float(recall_score(y_val, preds, zero_division=0)), 4),
        "val_f1": round(float(f1_score(y_val, preds, zero_division=0)), 4),
        "val_roc_auc": round(float(roc_auc_score(y_val, probs)), 4),
        "val_pr_auc": round(float(average_precision_score(y_val, probs)), 4),
    }

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    with mlflow.start_run(run_name="baseline_spring_logreg") as run:
        mlflow.log_params(
            {
                "model_family": "LogisticRegression",
                "training_period": "Spring (Feb/Mar/May)",
                "training_rows": len(train_df),
                "decision_threshold": BASELINE_THRESHOLD,
                "random_seed": RANDOM_SEED,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")
        model_uri = f"runs:/{run.info.run_id}/model"

        mv = mlflow.register_model(model_uri=model_uri, name=MLFLOW_REGISTERED_MODEL_NAME)
        client.set_model_version_tag(
            name=MLFLOW_REGISTERED_MODEL_NAME,
            version=mv.version,
            key="decision_threshold",
            value=f"{BASELINE_THRESHOLD:.4f}",
        )
        client.update_model_version(
            name=MLFLOW_REGISTERED_MODEL_NAME,
            version=mv.version,
            description=(
                "Baseline Model A (Spring LogisticRegression, thr=0.50). "
                f"Spring Val F1={metrics['val_f1']}, PR-AUC={metrics['val_pr_auc']}, "
                f"ROC-AUC={metrics['val_roc_auc']}."
            ),
        )
        client.transition_model_version_stage(
            name=MLFLOW_REGISTERED_MODEL_NAME,
            version=mv.version,
            stage="Production",
            archive_existing_versions=True,
        )
        client.set_registered_model_alias(MLFLOW_REGISTERED_MODEL_NAME, "production", mv.version)

    summary = {
        "model_name": MLFLOW_REGISTERED_MODEL_NAME,
        "version": str(mv.version),
        "stage": "Production",
        "decision_threshold": BASELINE_THRESHOLD,
        "run_id": run.info.run_id,
        "metrics": metrics,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "baseline_model.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(
        "Registered baseline %s v%s -> Production (Val F1=%.4f, PR-AUC=%.4f, AUC=%.4f)",
        MLFLOW_REGISTERED_MODEL_NAME,
        mv.version,
        metrics["val_f1"],
        metrics["val_pr_auc"],
        metrics["val_roc_auc"],
    )
    return summary


if __name__ == "__main__":
    train_and_register_baseline()
