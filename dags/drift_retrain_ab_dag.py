"""Airflow TaskFlow DAG: Drift Check -> Branch -> PyCaret AutoML -> MLflow Staging -> Webhook.

Implements Airflow 2.x best practices:
  - TaskFlow API (@dag, @task, @task.branch) with lightweight XCom IDs/URIs only
    (datasets stay on disk, model binaries stay in MLflow Artifact Store)
  - Typed DAG Params (batch_mode, psi_threshold) for safe manual triggers in UI
  - Concurrency & fault control: catchup=False, max_active_runs=1, retries, execution_timeout
  - Explicit TriggerRules:
      * pipeline_summary: NONE_FAILED_MIN_ONE_SUCCESS (joins both branch paths)
      * notify_pipeline_failure: ONE_FAILED (alerting hook on any upstream task failure)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import urllib.request
from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task
from airflow.models.param import Param
from airflow.utils.trigger_rule import TriggerRule

logger = logging.getLogger(__name__)

PROJECT_DIR = os.getenv("PROJECT_DIR", "/opt/project")
ML_PYTHON = os.getenv("ML_PYTHON", "/opt/ml_venv/bin/python")
ROUTER_URL = os.getenv("ROUTER_URL", "http://ab-router:8000")
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
DEFAULT_BATCH_MODE = os.getenv("DRIFT_BATCH_MODE", "drift")
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.20"))


def _parse_last_json_line(stdout: str) -> dict[str, Any]:
    """Extract the final JSON object emitted by an isolated ml_venv CLI script."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    return json.loads(stdout)


@dag(
    dag_id="ecommerce_drift_retrain_ab",
    description="Monitor seasonal PSI drift, run PyCaret AutoML, register to MLflow Staging",
    start_date=datetime(2026, 12, 22),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "mlops",
        "depends_on_past": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
        "execution_timeout": timedelta(minutes=20),
    },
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
)
def ecommerce_drift_retrain_pipeline() -> None:
    @task(execution_timeout=timedelta(minutes=5))
    def check_data_drift(**context: Any) -> dict[str, Any]:
        """Compute PSI + KS-test drift and return compact XCom summary only."""
        params = context.get("params") or {}
        batch_mode = str(params.get("batch_mode", DEFAULT_BATCH_MODE))
        threshold = str(params.get("psi_threshold", PSI_THRESHOLD))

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
        logger.info("Drift check summary: %s", summary)
        return summary

    @task.branch(execution_timeout=timedelta(minutes=1))
    def branch_on_drift(drift_summary: dict[str, Any]) -> str:
        """Route pipeline to AutoML retraining only when PSI exceeds threshold."""
        if drift_summary["drift_detected"]:
            return "train_automl_pycaret"
        return "skip_retraining"

    @task(execution_timeout=timedelta(minutes=2))
    def skip_retraining(drift_summary: dict[str, Any]) -> dict[str, Any]:
        """Record that batch distribution is stable and retraining is skipped."""
        logger.info(
            "No significant drift (max_psi=%.4f <= %.2f). Skipping retraining.",
            drift_summary["max_psi"],
            drift_summary["psi_threshold"],
        )
        return {"action": "skipped", "max_psi": drift_summary["max_psi"]}

    @task(execution_timeout=timedelta(minutes=15))
    def train_automl_pycaret(drift_summary: dict[str, Any]) -> dict[str, Any]:
        """Run PyCaret AutoML in /opt/ml_venv; pass only MLflow run_id & URI via XCom."""
        logger.info("Drift detected (max_psi=%.4f). Running PyCaret.", drift_summary["max_psi"])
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
        return {
            "best_model_name": result["best_model_name"],
            "decision_threshold": result["decision_threshold"],
            "candidate_run_id": result["candidate_run_id"],
            "model_uri": result["model_uri"],
            "cv_metrics": result["cv_metrics"],
        }

    @task(execution_timeout=timedelta(minutes=5))
    def register_model_staging(automl_meta: dict[str, Any]) -> dict[str, Any]:
        """Register winning PyCaret candidate from XCom URI into MLflow Staging."""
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
        return {
            "model_name": reg_info["model_name"],
            "version": reg_info["version"],
            "stage": reg_info["stage"],
            "decision_threshold": reg_info["decision_threshold"],
            "run_id": reg_info["run_id"],
        }

    @task(execution_timeout=timedelta(minutes=2))
    def notify_router_reload(reg_info: dict[str, Any]) -> dict[str, Any]:
        """Trigger FastAPI A/B router hot-reload webhook; raise on error so Airflow retries."""
        url = f"{ROUTER_URL.rstrip('/')}/webhook/reload"
        req = urllib.request.Request(url, data=b"{}", method="POST")
        req.add_header("Content-Type", "application/json")

        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Router webhook returned HTTP {resp.status} at {url}")
            body = json.loads(resp.read().decode("utf-8"))

        logger.info(
            "Router reloaded for %s v%s: %s", reg_info["model_name"], reg_info["version"], body
        )
        return {"action": "retrained_and_reloaded", "version": reg_info["version"], "router": body}

    @task(
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
        execution_timeout=timedelta(minutes=2),
    )
    def pipeline_summary(
        drift_summary: dict[str, Any],
        skipped_info: dict[str, Any] | None = None,
        reloaded_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Join node summarizing whichever branch executed cleanly."""
        outcome = reloaded_info or skipped_info or {"action": "unknown"}
        summary = {
            "batch_mode": drift_summary["batch_mode"],
            "max_psi": drift_summary["max_psi"],
            "drift_detected": drift_summary["drift_detected"],
            "outcome": outcome,
        }
        logger.info("Pipeline completed successfully: %s", summary)
        return summary

    @task(
        trigger_rule=TriggerRule.ONE_FAILED,
        execution_timeout=timedelta(minutes=2),
    )
    def notify_pipeline_failure(**context: Any) -> None:
        """Failure alert hook executed only if any upstream task fails."""
        dag_run = context.get("dag_run")
        run_id = dag_run.run_id if dag_run else "unknown"
        msg = f"Airflow DAG ecommerce_drift_retrain_ab failed (run_id={run_id})"
        logger.error(msg)
        if ALERT_WEBHOOK_URL:
            req = urllib.request.Request(
                ALERT_WEBHOOK_URL,
                data=json.dumps({"text": msg}).encode("utf-8"),
                method="POST",
            )
            req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=10) as resp:
                logger.info("Alert webhook notified: HTTP %s", resp.status)

    drift_summary = check_data_drift()
    branch = branch_on_drift(drift_summary)

    skipped = skip_retraining(drift_summary)
    automl_meta = train_automl_pycaret(drift_summary)
    reg_info = register_model_staging(automl_meta)
    reloaded = notify_router_reload(reg_info)

    branch >> [skipped, automl_meta]

    summary = pipeline_summary(
        drift_summary=drift_summary,
        skipped_info=skipped,
        reloaded_info=reloaded,
    )
    [skipped, reloaded] >> summary

    alert = notify_pipeline_failure()
    [drift_summary, skipped, automl_meta, reg_info, reloaded] >> alert


ecommerce_drift_retrain_pipeline()
