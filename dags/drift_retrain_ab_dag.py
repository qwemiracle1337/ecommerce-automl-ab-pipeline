"""Airflow DAG: Daily Data Drift Monitoring -> PyCaret AutoML -> MLflow Staging -> Router Webhook.

Runs daily (@daily) or on demand via Airflow UI / REST API.
Trigger with optional JSON config:
  - {"batch_mode": "no_drift"} -> verifies PSI <= threshold and branches to skip_retraining
  - {"batch_mode": "drift"}    -> detects seasonal PSI > 0.20, runs PyCaret AutoML, registers
                                  the best model to MLflow Staging, and reloads FastAPI router.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import urllib.request
from datetime import datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

logger = logging.getLogger(__name__)

PROJECT_DIR = os.getenv("PROJECT_DIR", "/opt/project")
ML_PYTHON = os.getenv("ML_PYTHON", "/opt/ml_venv/bin/python")
ROUTER_URL = os.getenv("ROUTER_URL", "http://ab-router:8000")
DEFAULT_BATCH_MODE = os.getenv("DRIFT_BATCH_MODE", "drift")
PSI_THRESHOLD = os.getenv("PSI_THRESHOLD", "0.20")


def check_data_drift_branch(**context: Any) -> str:
    """Compute PSI + KS-test drift and branch to AutoML retraining only if PSI > threshold."""
    dag_run = context.get("dag_run")
    conf = (dag_run.conf or {}) if dag_run else {}
    batch_mode = str(conf.get("batch_mode", DEFAULT_BATCH_MODE))
    threshold = str(conf.get("psi_threshold", PSI_THRESHOLD))

    logger.info("Running drift check: batch_mode=%s, psi_threshold=%s", batch_mode, threshold)

    # Ensure processed seasonal splits exist before running drift comparison
    ref_csv = os.path.join(PROJECT_DIR, "data", "processed", "reference_train.csv")
    if not os.path.exists(ref_csv):
        subprocess.run(
            [ML_PYTHON, "-m", "src.data_prep"],
            cwd=PROJECT_DIR,
            check=True,
        )

    proc = subprocess.run(
        [ML_PYTHON, "-m", "src.drift", "--mode", batch_mode, "--threshold", threshold],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(proc.stdout)
    max_psi = report["max_psi"]
    drift_detected = bool(report["drift_detected"])

    context["ti"].xcom_push(key="drift_report", value=report)
    logger.info(
        "Drift check result: max_psi=%.4f, threshold=%s, drift_detected=%s, features=%s",
        max_psi,
        threshold,
        drift_detected,
        report["drifted_features_psi"],
    )

    if drift_detected:
        return "train_automl_pycaret"
    return "skip_retraining"


def log_skip_retraining(**context: Any) -> None:
    """Record that current data batch is stable and retraining is skipped."""
    report = context["ti"].xcom_pull(task_ids="check_data_drift", key="drift_report")
    logger.info(
        "No significant drift detected (max_psi=%s <= %s). Skipping PyCaret retraining.",
        report.get("max_psi") if report else "n/a",
        report.get("psi_threshold") if report else PSI_THRESHOLD,
    )


def notify_router_webhook() -> None:
    """Send HTTP POST webhook to FastAPI A/B router so it hot-reloads the new Staging model."""
    url = f"{ROUTER_URL.rstrip('/')}/webhook/reload"
    req = urllib.request.Request(url, data=b"{}", method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            logger.info("FastAPI A/B router reloaded successfully (%s): %s", resp.status, body)
    except Exception as exc:
        logger.warning("Could not reach FastAPI router at %s (%s); continuing.", url, exc)


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="ecommerce_drift_retrain_ab",
    description="Monitor seasonal PSI drift, run PyCaret AutoML, register to MLflow Staging",
    default_args=default_args,
    start_date=datetime(2026, 12, 22),
    schedule="@daily",
    catchup=False,
    tags=["mlops", "drift", "pycaret", "mlflow", "ab-testing"],
) as dag:
    check_data_drift = BranchPythonOperator(
        task_id="check_data_drift",
        python_callable=check_data_drift_branch,
    )

    skip_retraining = PythonOperator(
        task_id="skip_retraining",
        python_callable=log_skip_retraining,
    )

    train_automl_pycaret = BashOperator(
        task_id="train_automl_pycaret",
        bash_command=f"cd {PROJECT_DIR} && {ML_PYTHON} -m src.train_automl",
    )

    register_model_staging = BashOperator(
        task_id="register_model_staging",
        bash_command=f"cd {PROJECT_DIR} && {ML_PYTHON} -m src.register_model",
    )

    notify_router_reload = PythonOperator(
        task_id="notify_router_reload",
        python_callable=notify_router_webhook,
    )

    check_data_drift >> [skip_retraining, train_automl_pycaret]
    train_automl_pycaret >> register_model_staging >> notify_router_reload
