"""FastAPI A/B Testing Router backed by MLflow Model Registry.

Routes live e-commerce session requests between:
  - Variant A: current Production model in MLflow Model Registry
  - Variant B: candidate Staging model in MLflow Model Registry

Features:
  - Shared deterministic feature engineering (src/features.py) for zero train/serve skew
  - Per-version decision_threshold loaded directly from MLflow Model Registry tags
  - Synchronous low-latency POST /predict with Pydantic validation
  - Non-blocking logging via FastAPI BackgroundTasks to SQLite + CSV
  - Dynamic runtime traffic split updates via POST /traffic (e.g. 70/30 -> 50/50)
  - Webhook POST /webhook/reload called by Airflow after new Staging registration
  - Ground-truth outcome ingestion via POST /feedback and POST /feedback/batch
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import random
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from mlflow.tracking import MlflowClient

from app.schemas import (
    FeedbackBatchRequest,
    FeedbackItem,
    HealthResponse,
    ModelSlotInfo,
    PredictRequest,
    PredictResponse,
    TrafficConfigRequest,
    TrafficConfigResponse,
)
from src.config import (
    AB_LOG_CSV,
    AB_LOG_DB,
    CONTACT_COST_USD,
    INCREMENTAL_TP_VALUE_USD,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    ROUTING_MODE,
    TRAFFIC_B_PERCENT,
)
from src.features import prepare_model_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "request_id",
    "timestamp_utc",
    "user_id",
    "model_variant",
    "model_stage",
    "model_version",
    "decision_threshold",
    "prediction",
    "probability",
    "offer_shown",
    "latency_ms",
    "actual_revenue",
    "net_profit_usd",
    "input_features",
]


@dataclass
class LoadedModel:
    model: Any | None = None
    stage: str = "None"
    version: str = "unloaded"
    threshold: float = 0.50

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


class ABLogStore:
    """Thread-safe 3NF SQLite + flat CSV logger for A/B predictions and ground-truth feedback.

    3NF domain schema in ab_logs.db (PRAGMA foreign_keys = ON):
      - users(user_id PK, first_seen_utc)
      - user_sessions(session_id PK, user_id FK, captured_at_utc, 16 atomic feature columns)
      - model_deployments(deployment_id PK, model_name, model_version, model_stage,
                          decision_threshold, loaded_at_utc)
      - predictions(request_id PK, session_id FK, deployment_id FK, variant_code,
                    timestamp_utc, prediction, probability, latency_ms)
      - purchase_feedback(feedback_id PK, request_id FK UNIQUE, actual_revenue,
                          net_profit_usd, feedback_utc)
      - v_ab_predictions_flat (SQL VIEW joining all 5 tables for CSV export & analysis)
    """

    def __init__(self, db_path: Path = AB_LOG_DB, csv_path: Path = AB_LOG_CSV) -> None:
        self.db_path = Path(db_path)
        self.csv_path = Path(csv_path)
        self._lock = threading.Lock()
        self._init_storage()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_storage(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as conn:
            # Clean up legacy schemas if an old SQLite file exists on disk
            existing_tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                ).fetchall()
            }
            if existing_tables & {"ab_predictions", "ab_variants", "session_features"}:
                conn.executescript(
                    """
                    DROP VIEW IF EXISTS v_ab_predictions_flat;
                    DROP TABLE IF EXISTS ab_feedback;
                    DROP TABLE IF EXISTS session_features;
                    DROP TABLE IF EXISTS ab_predictions;
                    DROP TABLE IF EXISTS model_deployments;
                    DROP TABLE IF EXISTS ab_variants;
                    """
                )

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    first_seen_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    captured_at_utc TEXT NOT NULL,
                    administrative INTEGER NOT NULL,
                    administrative_duration REAL NOT NULL,
                    informational INTEGER NOT NULL,
                    informational_duration REAL NOT NULL,
                    product_related INTEGER NOT NULL,
                    product_related_duration REAL NOT NULL,
                    bounce_rates REAL NOT NULL,
                    exit_rates REAL NOT NULL,
                    page_values REAL NOT NULL,
                    special_day REAL NOT NULL,
                    operating_systems INTEGER NOT NULL,
                    browser INTEGER NOT NULL,
                    region INTEGER NOT NULL,
                    traffic_type INTEGER NOT NULL,
                    weekend INTEGER NOT NULL CHECK (weekend IN (0, 1)),
                    visitor_type TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS model_deployments (
                    deployment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_stage TEXT NOT NULL,
                    decision_threshold REAL NOT NULL DEFAULT 0.5,
                    loaded_at_utc TEXT NOT NULL,
                    UNIQUE (model_name, model_version, model_stage, decision_threshold)
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    request_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    deployment_id INTEGER NOT NULL,
                    variant_code TEXT NOT NULL CHECK (variant_code IN ('A', 'B')),
                    timestamp_utc TEXT NOT NULL,
                    prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
                    probability REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES user_sessions(session_id),
                    FOREIGN KEY (deployment_id) REFERENCES model_deployments(deployment_id)
                );

                CREATE TABLE IF NOT EXISTS purchase_feedback (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    actual_revenue INTEGER NOT NULL CHECK (actual_revenue IN (0, 1)),
                    net_profit_usd REAL NOT NULL,
                    feedback_utc TEXT NOT NULL,
                    FOREIGN KEY (request_id) REFERENCES predictions(request_id)
                        ON DELETE CASCADE
                );

                CREATE VIEW IF NOT EXISTS v_ab_predictions_flat AS
                SELECT
                    p.request_id,
                    p.timestamp_utc,
                    u.user_id,
                    p.variant_code AS model_variant,
                    d.model_stage,
                    d.model_version,
                    d.decision_threshold,
                    p.prediction,
                    p.probability,
                    CASE WHEN p.prediction = 1 THEN 1 ELSE 0 END AS offer_shown,
                    p.latency_ms,
                    f.actual_revenue,
                    f.net_profit_usd,
                    json_object(
                        'Administrative', s.administrative,
                        'Administrative_Duration', s.administrative_duration,
                        'Informational', s.informational,
                        'Informational_Duration', s.informational_duration,
                        'ProductRelated', s.product_related,
                        'ProductRelated_Duration', s.product_related_duration,
                        'BounceRates', s.bounce_rates,
                        'ExitRates', s.exit_rates,
                        'PageValues', s.page_values,
                        'SpecialDay', s.special_day,
                        'OperatingSystems', s.operating_systems,
                        'Browser', s.browser,
                        'Region', s.region,
                        'TrafficType', s.traffic_type,
                        'Weekend', s.weekend,
                        'VisitorType', s.visitor_type
                    ) AS input_features
                FROM predictions p
                JOIN user_sessions s ON p.session_id = s.session_id
                JOIN users u ON s.user_id = u.user_id
                JOIN model_deployments d ON p.deployment_id = d.deployment_id
                LEFT JOIN purchase_feedback f ON p.request_id = f.request_id;
                """
            )
            conn.commit()

        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def _get_or_create_deployment_id(
        self,
        conn: sqlite3.Connection,
        model_name: str,
        model_version: str,
        model_stage: str,
        decision_threshold: float,
        timestamp_utc: str,
    ) -> int:
        conn.execute(
            """
            INSERT OR IGNORE INTO model_deployments (
                model_name, model_version, model_stage, decision_threshold, loaded_at_utc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (model_name, model_version, model_stage, decision_threshold, timestamp_utc),
        )
        row = conn.execute(
            """
            SELECT deployment_id FROM model_deployments
            WHERE model_name = ? AND model_version = ?
              AND model_stage = ? AND decision_threshold = ?
            """,
            (model_name, model_version, model_stage, decision_threshold),
        ).fetchone()
        return int(row[0])

    def log_prediction(self, record: dict[str, Any]) -> None:
        feat = (
            json.loads(record["input_features"])
            if isinstance(record["input_features"], str)
            else record["input_features"]
        )
        session_id = record.get("session_id") or str(uuid.uuid4())
        ts_utc = record["timestamp_utc"]

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO users (user_id, first_seen_utc) VALUES (?, ?)",
                    (record["user_id"], ts_utc),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO user_sessions (
                        session_id, user_id, captured_at_utc,
                        administrative, administrative_duration,
                        informational, informational_duration,
                        product_related, product_related_duration,
                        bounce_rates, exit_rates, page_values, special_day,
                        operating_systems, browser, region, traffic_type,
                        weekend, visitor_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        record["user_id"],
                        ts_utc,
                        int(feat["Administrative"]),
                        float(feat["Administrative_Duration"]),
                        int(feat["Informational"]),
                        float(feat["Informational_Duration"]),
                        int(feat["ProductRelated"]),
                        float(feat["ProductRelated_Duration"]),
                        float(feat["BounceRates"]),
                        float(feat["ExitRates"]),
                        float(feat["PageValues"]),
                        float(feat["SpecialDay"]),
                        int(feat["OperatingSystems"]),
                        int(feat["Browser"]),
                        int(feat["Region"]),
                        int(feat["TrafficType"]),
                        int(feat["Weekend"]),
                        str(feat["VisitorType"]),
                    ),
                )
                deployment_id = self._get_or_create_deployment_id(
                    conn=conn,
                    model_name=record.get("model_name", MLFLOW_REGISTERED_MODEL_NAME),
                    model_version=str(record["model_version"]),
                    model_stage=record["model_stage"],
                    decision_threshold=float(record["decision_threshold"]),
                    timestamp_utc=ts_utc,
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO predictions (
                        request_id, session_id, deployment_id, variant_code,
                        timestamp_utc, prediction, probability, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["request_id"],
                        session_id,
                        deployment_id,
                        record["model_variant"],
                        ts_utc,
                        int(record["prediction"]),
                        float(record["probability"]),
                        float(record["latency_ms"]),
                    ),
                )
                conn.commit()

            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([record.get(col, "") for col in CSV_COLUMNS])

    def update_feedback_batch(self, items: list[FeedbackItem]) -> int:
        """Attach ground-truth purchase outcome and incremental campaign net profit."""
        updated = 0
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                cur = conn.cursor()
                for item in items:
                    row = cur.execute(
                        "SELECT prediction FROM predictions WHERE request_id = ?",
                        (item.request_id,),
                    ).fetchone()
                    if row is None:
                        continue
                    pred = int(row[0])
                    actual = int(item.actual_revenue)
                    # Modeled incremental retargeting economics:
                    # TP -> expected incremental lift (margin * uplift) - contact cost
                    # FP -> wasted contact cost (-contact_cost)
                    # TN / FN -> no contact sent ($0 incremental cost)
                    if pred == 1 and actual == 1:
                        net_profit = round(INCREMENTAL_TP_VALUE_USD - CONTACT_COST_USD, 4)
                    elif pred == 1 and actual == 0:
                        net_profit = round(-CONTACT_COST_USD, 4)
                    else:
                        net_profit = 0.0
                    cur.execute(
                        """
                        INSERT INTO purchase_feedback (
                            request_id, actual_revenue, net_profit_usd, feedback_utc
                        ) VALUES (?, ?, ?, ?)
                        ON CONFLICT(request_id) DO UPDATE SET
                            actual_revenue = excluded.actual_revenue,
                            net_profit_usd = excluded.net_profit_usd,
                            feedback_utc = excluded.feedback_utc
                        """,
                        (item.request_id, actual, net_profit, now_utc),
                    )
                    updated += 1
                conn.commit()

                df = pd.read_sql_query(
                    "SELECT * FROM v_ab_predictions_flat ORDER BY timestamp_utc", conn
                )
                df.to_csv(self.csv_path, index=False)
        return updated

    def reset(self) -> None:
        """Clear prediction, session, and feedback logs before starting a fresh A/B experiment."""
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM purchase_feedback")
                conn.execute("DELETE FROM predictions")
                conn.execute("DELETE FROM user_sessions")
                conn.execute("DELETE FROM users")
                conn.execute("DELETE FROM model_deployments")
                conn.commit()
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT p.variant_code, d.model_version, COUNT(p.request_id),
                       AVG(p.latency_ms), COUNT(f.feedback_id)
                FROM predictions p
                JOIN model_deployments d ON p.deployment_id = d.deployment_id
                LEFT JOIN purchase_feedback f ON p.request_id = f.request_id
                GROUP BY p.variant_code, d.model_version
                """
            ).fetchall()
        return {
            "variants": [
                {
                    "variant": r[0],
                    "version": r[1],
                    "requests": r[2],
                    "avg_latency_ms": round(float(r[3] or 0.0), 3),
                    "with_feedback": int(r[4] or 0),
                }
                for r in rows
            ]
        }


class RouterState:
    """In-memory state holding loaded A/B models and live traffic split weights."""

    def __init__(self, log_store: ABLogStore | None = None) -> None:
        self.model_name = MLFLOW_REGISTERED_MODEL_NAME
        self.tracking_uri = MLFLOW_TRACKING_URI
        self.traffic_b_percent = TRAFFIC_B_PERCENT
        self.routing_mode = ROUTING_MODE
        self.model_a = LoadedModel(stage="Production")
        self.model_b = LoadedModel(stage="Staging")
        self.log_store = log_store or ABLogStore()
        self._lock = threading.RLock()

    def _load_stage(self, stage: str) -> LoadedModel:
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

    def reload_models(self) -> dict[str, Any]:
        with self._lock:
            self.model_a = self._load_stage("Production")
            self.model_b = self._load_stage("Staging")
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


state = RouterState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.reload_models()
    yield


app = FastAPI(
    title="E-Commerce Purchase Prediction A/B Router",
    description=(
        "FastAPI A/B routing service loading Production (A) and Staging (B) models from "
        "MLflow Model Registry, with per-version decision thresholds, dynamic traffic splits, "
        "and non-blocking logging."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if (state.model_a.is_loaded or state.model_b.is_loaded) else "degraded",
        model_name=state.model_name,
        model_a=ModelSlotInfo(
            loaded=state.model_a.is_loaded,
            stage=state.model_a.stage,
            version=state.model_a.version,
        ),
        model_b=ModelSlotInfo(
            loaded=state.model_b.is_loaded,
            stage=state.model_b.stage,
            version=state.model_b.version,
        ),
        traffic_a_percent=100 - state.traffic_b_percent,
        traffic_b_percent=state.traffic_b_percent,
        routing_mode=state.routing_mode,
    )


@app.get("/traffic", response_model=TrafficConfigResponse, tags=["A/B Traffic"])
def get_traffic() -> TrafficConfigResponse:
    return TrafficConfigResponse(
        traffic_a_percent=100 - state.traffic_b_percent,
        traffic_b_percent=state.traffic_b_percent,
        routing_mode=state.routing_mode,
    )


@app.post("/traffic", response_model=TrafficConfigResponse, tags=["A/B Traffic"])
def update_traffic(payload: TrafficConfigRequest) -> TrafficConfigResponse:
    with state._lock:
        state.traffic_b_percent = payload.traffic_b_percent
        if payload.routing_mode is not None:
            state.routing_mode = payload.routing_mode
    logger.info(
        "Updated A/B traffic split: A=%d%%, B=%d%% (mode=%s)",
        100 - state.traffic_b_percent,
        state.traffic_b_percent,
        state.routing_mode,
    )
    return get_traffic()


@app.post("/webhook/reload", tags=["Webhooks"])
def webhook_reload() -> dict[str, Any]:
    """Webhook endpoint triggered by Airflow after registering a new model in MLflow."""
    reloaded = state.reload_models()
    return {"status": "reloaded", **reloaded}


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(request: PredictRequest, background_tasks: BackgroundTasks) -> PredictResponse:
    t0 = time.perf_counter()
    variant = state.choose_variant(request.user_id)
    slot = state.model_b if variant == "B" else state.model_a

    if not slot.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="No trained model loaded from MLflow Registry. Run baseline/AutoML first.",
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
        "model_name": state.model_name,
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
    background_tasks.add_task(state.log_store.log_prediction, log_record)

    return PredictResponse(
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


@app.post("/feedback", tags=["Feedback"])
def submit_feedback(item: FeedbackItem) -> dict[str, Any]:
    updated = state.log_store.update_feedback_batch([item])
    if updated == 0:
        raise HTTPException(status_code=404, detail=f"request_id {item.request_id} not found")
    return {"status": "ok", "updated": updated}


@app.post("/feedback/batch", tags=["Feedback"])
def submit_feedback_batch(payload: FeedbackBatchRequest) -> dict[str, Any]:
    updated = state.log_store.update_feedback_batch(payload.items)
    return {"status": "ok", "updated": updated}


@app.post("/logs/reset", tags=["System"])
def reset_logs() -> dict[str, str]:
    state.log_store.reset()
    return {"status": "cleared"}


@app.get("/stats", tags=["A/B Traffic"])
def get_stats() -> dict[str, Any]:
    return {
        "traffic": {
            "a_percent": 100 - state.traffic_b_percent,
            "b_percent": state.traffic_b_percent,
            "routing_mode": state.routing_mode,
        },
        **state.log_store.summary(),
    }
