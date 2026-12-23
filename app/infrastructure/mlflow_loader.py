"""MLflow Model Registry loader for Production and Staging model slots."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.config import MLFLOW_REGISTERED_MODEL_NAME, MLFLOW_TRACKING_URI

logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    model: Any | None = None
    stage: str = "None"
    version: str = "unloaded"
    threshold: float = 0.50

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


class MLflowModelLoader:
    """Loads sklearn pipelines and decision_threshold tags from MLflow Model Registry."""

    def __init__(
        self,
        model_name: str = MLFLOW_REGISTERED_MODEL_NAME,
        tracking_uri: str = MLFLOW_TRACKING_URI,
    ) -> None:
        self.model_name = model_name
        self.tracking_uri = tracking_uri

    def load_stage(self, stage: str) -> LoadedModel:
        mlflow.set_tracking_uri(self.tracking_uri)
        client = MlflowClient(tracking_uri=self.tracking_uri)
        try:
            versions = client.get_latest_versions(self.model_name, stages=[stage])
            if not versions:
                logger.info("No model registered in stage '%s' for %s", stage, self.model_name)
                return LoadedModel(stage=stage)
            latest = versions[0]
            mv_full = client.get_model_version(self.model_name, latest.version)
            thr_raw = (mv_full.tags or {}).get("decision_threshold", "0.50")
            threshold = float(thr_raw)

            model_uri = f"models:/{self.model_name}/{stage}"
            loaded = mlflow.sklearn.load_model(model_uri)
            logger.info(
                "Loaded %s stage=%s version=%s thr=%.2f from MLflow Registry",
                self.model_name,
                stage,
                latest.version,
                threshold,
            )
            return LoadedModel(
                model=loaded,
                stage=stage,
                version=str(latest.version),
                threshold=threshold,
            )
        except Exception as exc:
            logger.warning("Could not load stage '%s' from MLflow (%s)", stage, exc)
            return LoadedModel(stage=stage)
