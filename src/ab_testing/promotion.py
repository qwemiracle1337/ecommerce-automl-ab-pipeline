"""MLflow Model Registry promotion and router webhook notification."""

from __future__ import annotations

import logging
import urllib.request
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from src.config import MLFLOW_REGISTERED_MODEL_NAME, MLFLOW_TRACKING_URI, ROUTER_URL

logger = logging.getLogger(__name__)


def promote_staging_to_production(version: str, report: dict[str, Any]) -> None:
    """Promote winning Staging model to Production in MLflow Registry and reload router."""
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
