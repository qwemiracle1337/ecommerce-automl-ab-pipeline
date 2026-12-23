"""Automated model selection via PyCaret AutoML + out-of-fold F1 threshold optimization."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from pycaret.classification import ClassificationExperiment
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import (
    AUTOML_CV_FOLDS,
    AUTOML_INCLUDE_MODELS,
    AUTOML_SORT_METRIC,
    DRIFT_TRAIN_BATCH_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET_COL,
)
from src.features import build_preprocessor, prepare_model_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def tune_oof_f1_threshold(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = AUTOML_CV_FOLDS,
) -> tuple[float, dict[str, float]]:
    """Select the F1-optimal probability threshold strictly on out-of-fold CV predictions.

    Out-of-fold threshold tuning avoids leaking holdout test data while handling class
    imbalance cleanly without distorting tree probability calibration.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    oof_probs = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]

    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.arange(0.15, 0.71, 0.02):
        preds = (oof_probs >= thr).astype(int)
        score = float(f1_score(y, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)

    best_preds = (oof_probs >= best_thr).astype(int)
    oof_metrics = {
        "oof_f1_tuned": round(float(f1_score(y, best_preds, zero_division=0)), 4),
        "oof_precision_tuned": round(float(precision_score(y, best_preds, zero_division=0)), 4),
        "oof_recall_tuned": round(float(recall_score(y, best_preds, zero_division=0)), 4),
        "oof_pr_auc": round(float(average_precision_score(y, oof_probs)), 4),
    }
    return round(best_thr, 2), oof_metrics


def run_pycaret_automl(
    train_path: Path = DRIFT_TRAIN_BATCH_PATH,
    output_meta_path: Path | None = None,
) -> dict[str, Any]:
    """Run fully automated PyCaret AutoML pipeline: setup -> compare_models -> save_model.

    Every candidate model is logged automatically to MLflow via ``log_experiment=True``.
    The winning estimator is wrapped in the shared lightweight sklearn Pipeline, its
    classification threshold is tuned strictly via out-of-fold CV on F1, and the artifact
    is logged to MLflow for Staging registration.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(train_path)
    X_model = prepare_model_frame(raw_df)
    y_model = raw_df[TARGET_COL].astype(int)
    train_df = X_model.copy()
    train_df[TARGET_COL] = y_model.values

    logger.info(
        "Starting PyCaret AutoML on %s (%d rows, %d features, positive rate=%.2f%%)",
        train_path.name,
        len(train_df),
        X_model.shape[1],
        y_model.mean() * 100,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    exp = ClassificationExperiment()
    exp.setup(
        data=train_df,
        target=TARGET_COL,
        numeric_features=MODEL_NUMERIC_FEATURES,
        categorical_features=MODEL_CATEGORICAL_FEATURES,
        session_id=RANDOM_SEED,
        fold=AUTOML_CV_FOLDS,
        n_jobs=1,
        log_experiment=True,
        experiment_name=MLFLOW_EXPERIMENT_NAME,
        log_plots=False,
        verbose=False,
        html=False,
    )

    best_model = exp.compare_models(
        include=AUTOML_INCLUDE_MODELS,
        sort=AUTOML_SORT_METRIC,
        verbose=False,
    )
    leaderboard = exp.pull().reset_index(drop=True)
    top_row = leaderboard.iloc[0].to_dict()
    best_model_name = str(top_row.get("Model", type(best_model).__name__))

    final_pipeline = exp.finalize_model(best_model)
    saved_base = MODELS_DIR / "pycaret_best_model"
    exp.save_model(final_pipeline, str(saved_base), verbose=False)
    saved_pkl = Path(f"{saved_base}.pkl")
    logger.info("Saved finalized PyCaret best model (%s) to %s", best_model_name, saved_pkl)

    leaderboard_path = REPORTS_DIR / "pycaret_leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)

    cv_metrics = {
        "cv_accuracy": round(float(top_row.get("Accuracy", 0.0)), 4),
        "cv_auc": round(float(top_row.get("AUC", 0.0)), 4),
        "cv_recall": round(float(top_row.get("Recall", 0.0)), 4),
        "cv_precision": round(float(top_row.get("Prec.", 0.0)), 4),
        "cv_f1": round(float(top_row.get("F1", 0.0)), 4),
    }

    serving_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clone(best_model)),
        ]
    )
    # Tune probability threshold strictly on OOF CV before final fit
    opt_threshold, oof_metrics = tune_oof_f1_threshold(serving_pipeline, X_model, y_model)
    serving_pipeline.fit(X_model, y_model)
    cv_metrics.update(oof_metrics)

    # Close PyCaret's parent "Session Initialized" run before logging candidate
    while mlflow.active_run() is not None:
        mlflow.end_run()

    with mlflow.start_run(run_name=f"pycaret_candidate_{best_model_name}") as run:
        mlflow.log_params(
            {
                "automl_engine": "pycaret",
                "best_model_name": best_model_name,
                "sort_metric": AUTOML_SORT_METRIC,
                "cv_folds": AUTOML_CV_FOLDS,
                "decision_threshold": opt_threshold,
                "training_file": train_path.name,
                "training_rows": len(train_df),
                "random_seed": RANDOM_SEED,
            }
        )
        mlflow.log_metrics(cv_metrics)
        mlflow.log_artifact(str(leaderboard_path), artifact_path="automl")
        mlflow.sklearn.log_model(serving_pipeline, artifact_path="model")
        candidate_run_id = run.info.run_id

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "best_model_name": best_model_name,
        "decision_threshold": opt_threshold,
        "candidate_run_id": candidate_run_id,
        "model_uri": f"runs:/{candidate_run_id}/model",
        "saved_model_path": str(saved_pkl),
        "leaderboard_path": str(leaderboard_path),
        "cv_metrics": cv_metrics,
    }
    meta_path = output_meta_path or (REPORTS_DIR / "automl_result.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logger.info(
        "PyCaret AutoML finished: best=%s | CV F1=%.4f | OOF tuned F1=%.4f (thr=%.2f, R=%.4f)",
        best_model_name,
        cv_metrics["cv_f1"],
        cv_metrics["oof_f1_tuned"],
        opt_threshold,
        cv_metrics["oof_recall_tuned"],
    )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run PyCaret AutoML with OOF F1 threshold tuning.")
    parser.add_argument("--print-json", action="store_true", help="Print compact JSON to stdout.")
    args = parser.parse_args()
    res = run_pycaret_automl()
    if args.print_json:
        print(json.dumps(res, ensure_ascii=False))
