"""Business logic for online A/B traffic routing, inference, and feedback economics."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from app.infrastructure.mlflow_loader import LoadedModel, MLflowModelLoader
from app.repositories.ab_log_repository import ABLogRepository
from app.schemas import (
    FeedbackItem,
    HealthResponse,
    ModelSlotInfo,
    PredictRequest,
    PredictResponse,
    TrafficConfigRequest,
    TrafficConfigResponse,
)
from src.config import (
    CONTACT_COST_USD,
    INCREMENTAL_TP_VALUE_USD,
    ROUTING_MODE,
    TRAFFIC_B_PERCENT,
)
from src.features import prepare_model_frame

logger = logging.getLogger(__name__)


def compute_incremental_net_profit(prediction: int, actual_revenue: int) -> float:
    """Compute modeled incremental retargeting net profit for a single session."""
    if prediction == 1 and actual_revenue == 1:
        return round(INCREMENTAL_TP_VALUE_USD - CONTACT_COST_USD, 4)
    if prediction == 1 and actual_revenue == 0:
        return round(-CONTACT_COST_USD, 4)
    return 0.0


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before any model is loaded."""


class ABRouterService:
    """Coordinates A/B traffic splitting, model scoring, feedback economics, and reloads."""

    def __init__(
        self,
        repository: ABLogRepository,
        model_loader: MLflowModelLoader,
        traffic_b_percent: int = TRAFFIC_B_PERCENT,
        routing_mode: str = ROUTING_MODE,
    ) -> None:
        self.repository = repository
        self.model_loader = model_loader
        self.traffic_b_percent = traffic_b_percent
        self.routing_mode = routing_mode
        self.model_a = LoadedModel(stage="Production")
        self.model_b = LoadedModel(stage="Staging")
        self._lock = threading.RLock()

    def reload_models(self) -> dict[str, Any]:
        with self._lock:
            self.model_a = self.model_loader.load_stage("Production")
            self.model_b = self.model_loader.load_stage("Staging")
            return {
                "model_a": {
                    "loaded": self.model_a.is_loaded,
                    "version": self.model_a.version,
                    "threshold": self.model_a.threshold,
                },
                "model_b": {
                    "loaded": self.model_b.is_loaded,
                    "version": self.model_b.version,
                    "threshold": self.model_b.threshold,
                },
            }

    def choose_variant(self, user_id: str) -> str:
        """Select variant A (Production) or B (Staging) based on traffic weights."""
        with self._lock:
            if not self.model_b.is_loaded:
                return "A"
            if not self.model_a.is_loaded:
                return "B"
            if self.traffic_b_percent <= 0:
                return "A"
            if self.traffic_b_percent >= 100:
                return "B"

            if self.routing_mode == "random":
                bucket = random.randint(0, 99)
            else:
                digest = hashlib.md5(user_id.encode("utf-8")).hexdigest()
                bucket = int(digest[:8], 16) % 100
            return "B" if bucket < self.traffic_b_percent else "A"

    def get_health(self) -> HealthResponse:
        return HealthResponse(
            status="ok" if (self.model_a.is_loaded or self.model_b.is_loaded) else "degraded",
            model_name=self.model_loader.model_name,
            model_a=ModelSlotInfo(
                loaded=self.model_a.is_loaded,
                stage=self.model_a.stage,
                version=self.model_a.version,
            ),
            model_b=ModelSlotInfo(
                loaded=self.model_b.is_loaded,
                stage=self.model_b.stage,
                version=self.model_b.version,
            ),
            traffic_a_percent=100 - self.traffic_b_percent,
            traffic_b_percent=self.traffic_b_percent,
            routing_mode=self.routing_mode,
        )

    def get_traffic(self) -> TrafficConfigResponse:
        return TrafficConfigResponse(
            traffic_a_percent=100 - self.traffic_b_percent,
            traffic_b_percent=self.traffic_b_percent,
            routing_mode=self.routing_mode,
        )

    def update_traffic(self, payload: TrafficConfigRequest) -> TrafficConfigResponse:
        with self._lock:
            self.traffic_b_percent = payload.traffic_b_percent
            if payload.routing_mode is not None:
                self.routing_mode = payload.routing_mode
        logger.info(
            "Updated A/B traffic split: A=%d%%, B=%d%% (mode=%s)",
            100 - self.traffic_b_percent,
            self.traffic_b_percent,
            self.routing_mode,
        )
        return self.get_traffic()

    def predict(self, request: PredictRequest) -> tuple[PredictResponse, dict[str, Any]]:
        """Score a session and return both API response and log payload for background save."""
        t0 = time.perf_counter()
        variant = self.choose_variant(request.user_id)
        slot = self.model_b if variant == "B" else self.model_a

        if not slot.is_loaded:
            raise ModelNotLoadedError(
                "No trained model loaded from MLflow Registry. Run baseline/AutoML first."
            )

        feat_dict = request.features.model_dump()
        row_df = prepare_model_frame(pd.DataFrame([feat_dict]))

        if hasattr(slot.model, "predict_proba"):
            prob = float(slot.model.predict_proba(row_df)[0][1])
            pred = int(prob >= slot.threshold)
        else:
            pred = int(slot.model.predict(row_df)[0])
            prob = float(pred)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        request_id = str(uuid.uuid4())
        offer_shown = pred == 1

        log_record = {
            "request_id": request_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "user_id": request.user_id,
            "model_name": self.model_loader.model_name,
            "model_variant": variant,
            "model_stage": slot.stage,
            "model_version": slot.version,
            "decision_threshold": slot.threshold,
            "prediction": pred,
            "probability": round(prob, 6),
            "offer_shown": offer_shown,
            "latency_ms": latency_ms,
            "actual_revenue": None,
            "net_profit_usd": None,
            "input_features": json.dumps(feat_dict, ensure_ascii=False),
        }
        response = PredictResponse(
            request_id=request_id,
            user_id=request.user_id,
            model_variant=variant,
            model_stage=slot.stage,
            model_version=slot.version,
            prediction=pred,
            probability=round(prob, 4),
            offer_shown=offer_shown,
            latency_ms=latency_ms,
        )
        return response, log_record

    def record_feedback_batch(self, items: list[FeedbackItem]) -> int:
        preds = self.repository.get_predictions_by_ids([item.request_id for item in items])
        to_persist: list[tuple[str, int, float]] = []
        for item in items:
            if item.request_id not in preds:
                continue
            actual = int(item.actual_revenue)
            profit = compute_incremental_net_profit(preds[item.request_id], actual)
            to_persist.append((item.request_id, actual, profit))
        return self.repository.save_feedback_batch(to_persist)

    def reset_logs(self) -> None:
        self.repository.reset()

    def get_stats(self) -> dict[str, Any]:
        return {
            "traffic": {
                "a_percent": 100 - self.traffic_b_percent,
                "b_percent": self.traffic_b_percent,
                "routing_mode": self.routing_mode,
            },
            "variants": self.repository.get_variant_summary(),
        }
