"""FastAPI HTTP endpoints for A/B inference, traffic management, webhooks, and feedback."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request

from app.schemas import (
    FeedbackBatchRequest,
    FeedbackItem,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TrafficConfigRequest,
    TrafficConfigResponse,
)
from app.services.ab_router_service import ABRouterService, ModelNotLoadedError

router = APIRouter()


def get_router_service(request: Request) -> ABRouterService:
    return request.app.state.router_service


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(service: ABRouterService = Depends(get_router_service)) -> HealthResponse:
    return service.get_health()


@router.get("/traffic", response_model=TrafficConfigResponse, tags=["A/B Traffic"])
def get_traffic(service: ABRouterService = Depends(get_router_service)) -> TrafficConfigResponse:
    return service.get_traffic()


@router.post("/traffic", response_model=TrafficConfigResponse, tags=["A/B Traffic"])
def update_traffic(
    payload: TrafficConfigRequest,
    service: ABRouterService = Depends(get_router_service),
) -> TrafficConfigResponse:
    return service.update_traffic(payload)


@router.post("/webhook/reload", tags=["Webhooks"])
def webhook_reload(service: ABRouterService = Depends(get_router_service)) -> dict[str, Any]:
    """Webhook endpoint triggered by Airflow after registering a new model in MLflow."""
    return {"status": "reloaded", **service.reload_models()}


@router.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(
    payload: PredictRequest,
    background_tasks: BackgroundTasks,
    service: ABRouterService = Depends(get_router_service),
) -> PredictResponse:
    try:
        response, log_record = service.predict(payload)
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    background_tasks.add_task(service.repository.save_prediction, log_record)
    return response


@router.post("/feedback", tags=["Feedback"])
def submit_feedback(
    item: FeedbackItem,
    service: ABRouterService = Depends(get_router_service),
) -> dict[str, Any]:
    updated = service.record_feedback_batch([item])
    if updated == 0:
        raise HTTPException(status_code=404, detail=f"request_id {item.request_id} not found")
    return {"status": "ok", "updated": updated}


@router.post("/feedback/batch", tags=["Feedback"])
def submit_feedback_batch(
    payload: FeedbackBatchRequest,
    service: ABRouterService = Depends(get_router_service),
) -> dict[str, Any]:
    updated = service.record_feedback_batch(payload.items)
    return {"status": "ok", "updated": updated}


@router.post("/logs/reset", tags=["System"])
def reset_logs(service: ABRouterService = Depends(get_router_service)) -> dict[str, str]:
    service.reset_logs()
    return {"status": "cleared"}


@router.get("/stats", tags=["A/B Traffic"])
def get_stats(service: ABRouterService = Depends(get_router_service)) -> dict[str, Any]:
    return service.get_stats()
