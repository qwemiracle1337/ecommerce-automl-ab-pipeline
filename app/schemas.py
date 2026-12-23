"""Pydantic request and response schemas for the FastAPI A/B router."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SessionFeatures(BaseModel):
    """Input behavioral features of an e-commerce user session (UCI Online Shoppers schema)."""

    Administrative: int = Field(..., ge=0, examples=[2])
    Administrative_Duration: float = Field(..., ge=0.0, examples=[65.5])
    Informational: int = Field(..., ge=0, examples=[0])
    Informational_Duration: float = Field(..., ge=0.0, examples=[0.0])
    ProductRelated: int = Field(..., ge=0, examples=[34])
    ProductRelated_Duration: float = Field(..., ge=0.0, examples=[1120.4])
    BounceRates: float = Field(..., ge=0.0, le=1.0, examples=[0.01])
    ExitRates: float = Field(..., ge=0.0, le=1.0, examples=[0.025])
    PageValues: float = Field(..., ge=0.0, examples=[18.4])
    SpecialDay: float = Field(..., ge=0.0, le=1.0, examples=[0.0])
    OperatingSystems: int = Field(..., ge=1, examples=[2])
    Browser: int = Field(..., ge=1, examples=[2])
    Region: int = Field(..., ge=1, examples=[1])
    TrafficType: int = Field(..., ge=1, examples=[2])
    Weekend: int = Field(..., ge=0, le=1, examples=[0])
    VisitorType: str = Field(..., examples=["Returning_Visitor"])


class PredictRequest(BaseModel):
    user_id: str = Field(..., min_length=1, examples=["user_1042"])
    features: SessionFeatures


class PredictResponse(BaseModel):
    request_id: str
    user_id: str
    model_variant: Literal["A", "B"]
    model_stage: str
    model_version: str
    prediction: int
    probability: float
    offer_shown: bool
    latency_ms: float


class TrafficConfigRequest(BaseModel):
    traffic_b_percent: int = Field(..., ge=0, le=100, examples=[50])
    routing_mode: Literal["deterministic", "random"] | None = Field(
        default=None, examples=["deterministic"]
    )


class TrafficConfigResponse(BaseModel):
    traffic_a_percent: int
    traffic_b_percent: int
    routing_mode: str


class FeedbackItem(BaseModel):
    request_id: str
    actual_revenue: int = Field(..., ge=0, le=1)


class FeedbackBatchRequest(BaseModel):
    items: list[FeedbackItem]


class ModelSlotInfo(BaseModel):
    loaded: bool
    stage: str
    version: str


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_a: ModelSlotInfo
    model_b: ModelSlotInfo
    traffic_a_percent: int
    traffic_b_percent: int
    routing_mode: str
