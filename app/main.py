"""FastAPI application composition root for the A/B Testing Router."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.infrastructure.mlflow_loader import MLflowModelLoader
from app.repositories.ab_log_repository import ABLogRepository
from app.services.ab_router_service import ABRouterService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def create_app(service: ABRouterService | None = None) -> FastAPI:
    router_service = service or ABRouterService(
        repository=ABLogRepository(),
        model_loader=MLflowModelLoader(),
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.router_service.reload_models()
        yield

    application = FastAPI(
        title="E-Commerce Purchase Prediction A/B Router",
        description=(
            "FastAPI A/B routing service loading Production (A) and Staging (B) models from "
            "MLflow Model Registry, with per-version decision thresholds, dynamic traffic splits, "
            "and non-blocking 3NF logging."
        ),
        version="1.2.0",
        lifespan=lifespan,
    )
    application.state.router_service = router_service
    application.include_router(router)
    return application


app = create_app()
