"""Airflow DAG: Daily Data Drift Monitoring -> PyCaret AutoML -> MLflow Staging -> Router Webhook.

Runs daily (@daily) or manually via Airflow UI / REST API with typed DAG Params:
  - batch_mode = "no_drift" -> PSI <= threshold -> branches to skip_retraining
  - batch_mode = "drift"    -> PSI > threshold  -> PyCaret AutoML -> MLflow Staging -> Webhook

All lightweight task metadata (drift summary, candidate run_id/URI/threshold, registered version)
flows end-to-end via Airflow XCom without relying on shared local JSON files between tasks.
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
from airflow.models.param import Param
from airflow.operators.python import BranchPythonOperator, PythonOperator

logger = logging.getLogger(__name__)

PROJECT_DIR = os.getenv("PROJECT_DIR", "/opt/project")
ML_PYTHON = os.getenv("ML_PYTHON", "/opt/ml_venv/bin/python")
ROUTER_URL = os.getenv("ROUTER_URL", "http://ab-router:8000")
DEFAULT_BATCH_MODE = os.getenv("DRIFT_BATCH_MODE", "drift")
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.20"))


def _parse_last_json_line(stdout: str) -> dict[str, Any]:
    """Extract the final JSON object emitted by an isolated ml_venv CLI script."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    return json.loads(stdout)


def check_data_drift_branch(**context: Any) -> str:
    """Compute PSI + KS-test drift, push compact XCom summary, and branch."""
    params = context.get("params") or {}
    batch_mode = str(params.get("batch_mode", DEFAULT_BATCH_MODE))
    threshold = str(params.get("psi_threshold", PSI_THRESHOLD))

    logger.info("Running drift check: batch_mode=%s, psi_threshold=%s", batch_mode, threshold)

    ref_csv = os.path.join(PROJECT_DIR, "data", "processed", "reference_train.csv")
    if not os.path.exists(ref_csv):
        subprocess.run([ML_PYTHON, "-m", "src.data_prep"], cwd=PROJECT_DIR, check=True)

    proc = subprocess.run(
        [ML_PYTHON, "-m", "src.drift", "--mode", batch_mode, "--threshold", threshold],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(proc.stdout)
    summary = {
        "batch_mode": batch_mode,
        "max_psi": report["max_psi"],
        "psi_threshold": report["psi_threshold"],
        "drift_detected": bool(report["drift_detected"]),
        "drifted_features_psi": report["drifted_features_psi"],
    }
    context["ti"].xcom_push(key="drift_summary", value=summary)
    logger.info("Drift summary pushed to XCom: %s", summary)

    if summary["drift_detected"]:
        return "train_automl_pycaret"
    return "skip_retraining"


def log_skip_retraining(**context: Any) -> dict[str, Any]:
    """Log stable batch metrics pulled from XCom when retraining is skipped."""
    summary = context["ti"].xcom_pull(task_ids="check_data_drift", key="drift_summary") or {}
    logger.info(
        "No significant drift (max_psi=%s <= %s). Skipping PyCaret retraining.",
        summary.get("max_psi", "n/a"),
        summary.get("psi_threshold", PSI_THRESHOLD),
    )
    return {"action": "skipped", **summary}


def run_train_automl(**context: Any) -> dict[str, Any]:
    """Run PyCaret AutoML in /opt/ml_venv and push lightweight candidate metadata to XCom."""
    summary = context["ti"].xcom_pull(task_ids="check_data_drift", key="drift_summary") or {}
    logger.info("Starting PyCaret AutoML after drift (max_psi=%s)", summary.get("max_psi"))

    proc = subprocess.run(
        [ML_PYTHON, "-m", "src.train_automl", "--print-json"],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    )
    if proc.stderr:
        logger.info("PyCaret logs:\n%s", proc.stderr.strip())

    result = _parse_last_json_line(proc.stdout)
    xcom_meta = {
        "best_model_name": result["best_model_name"],
        "decision_threshold": result["decision_threshold"],
        "candidate_run_id": result["candidate_run_id"],
        "model_uri": result["model_uri"],
        "cv_metrics": result["cv_metrics"],
    }
    logger.info("AutoML candidate pushed to XCom: %s", xcom_meta)
    return xcom_meta


def run_register_staging(**context: Any) -> dict[str, Any]:
    """Pull AutoML candidate metadata from XCom and register it in MLflow Staging."""
    automl_meta = context["ti"].xcom_pull(task_ids="train_automl_pycaret")
    if not automl_meta:
        raise ValueError("Missing AutoML metadata in XCom from train_automl_pycaret")

    proc = subprocess.run(
        [
            ML_PYTHON,
            "-m",
            "src.register_model",
            "--meta-json",
            json.dumps(automl_meta),
            "--print-json",
        ],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    )
    if proc.stderr:
        logger.info("MLflow registration logs:\n%s", proc.stderr.strip())

    reg_info = _parse_last_json_line(proc.stdout)
    xcom_reg = {
        "model_name": reg_info["model_name"],
        "version": reg_info["version"],
        "stage": reg_info["stage"],
        "decision_threshold": reg_info["decision_threshold"],
        "run_id": reg_info["run_id"],
    }
    logger.info("Registered Staging model pushed to XCom: %s", xcom_reg)
    return xcom_reg


def notify_router_webhook(**context: Any) -> dict[str, Any]:
    """Trigger FastAPI A/B router hot-reload webhook; fail task on non-200 so Airflow retries."""
    reg_info = context["ti"].xcom_pull(task_ids="register_model_staging") or {}
    url = f"{ROUTER_URL.rstrip('/')}/webhook/reload"
    req = urllib.request.Request(url, data=b"{}", method="POST")
    req.add_header("Content-Type", "application/json")

    with urllib.request.urlopen(req, timeout=30) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Router webhook returned HTTP {resp.status} at {url}")
        body = json.loads(resp.read().decode("utf-8"))

    logger.info(
        "Router reloaded after registering %s v%s (%s): %s",
        reg_info.get("model_name"),
        reg_info.get("version"),
        reg_info.get("stage"),
        body,
    )
    return {"registered": reg_info, "router_response": body}


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=20),
}

with DAG(
    dag_id="ecommerce_drift_retrain_ab",
    description="Monitor seasonal PSI drift, run PyCaret AutoML, register to MLflow Staging",
    default_args=default_args,
    start_date=datetime(2026, 12, 22),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    params={
        "batch_mode": Param(
            default=DEFAULT_BATCH_MODE,
            type="string",
            enum=["drift", "no_drift"],
            description="Data batch mode to check for seasonal drift",
        ),
        "psi_threshold": Param(
            default=PSI_THRESHOLD,
            type="number",
            minimum=0.01,
            maximum=2.0,
            description="Max PSI threshold that triggers PyCaret AutoML retraining",
        ),
    },
    tags=["mlops", "drift", "pycaret", "mlflow", "ab-testing"],
) as dag:
    check_data_drift = BranchPythonOperator(
        task_id="check_data_drift",
        python_callable=check_data_drift_branch,
        execution_timeout=timedelta(minutes=5),
    )

    skip_retraining = PythonOperator(
        task_id="skip_retraining",
        python_callable=log_skip_retraining,
        execution_timeout=timedelta(minutes=2),
    )

    train_automl_pycaret = PythonOperator(
        task_id="train_automl_pycaret",
        python_callable=run_train_automl,
        execution_timeout=timedelta(minutes=15),
    )

    register_model_staging = PythonOperator(
        task_id="register_model_staging",
        python_callable=run_register_staging,
        execution_timeout=timedelta(minutes=5),
    )

    notify_router_reload = PythonOperator(
        task_id="notify_router_reload",
        python_callable=notify_router_webhook,
        execution_timeout=timedelta(minutes=2),
    )

    check_data_drift >> [skip_retraining, train_automl_pycaret]
    train_automl_pycaret >> register_model_staging >> notify_router_reload
