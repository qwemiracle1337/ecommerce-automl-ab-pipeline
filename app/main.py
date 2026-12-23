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

    3NF schema in ab_logs.db (PRAGMA foreign_keys = ON):
      - ab_variants(variant_code PK, model_stage)
      - model_deployments(deployment_id PK, variant_code FK, model_name, model_version,
                          decision_threshold)
      - ab_predictions(request_id PK, deployment_id FK, timestamp_utc, user_id,
                       prediction, probability, latency_ms)
      - session_features(request_id PK/FK, 16 atomic typed feature columns)
      - ab_feedback(request_id PK/FK, actual_revenue, net_profit_usd, feedback_utc)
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
            # Drop legacy single-table schema if present before creating 3NF tables
            existing_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(ab_predictions)").fetchall()
            }
            if existing_cols and "deployment_id" not in existing_cols:
                conn.execute("DROP TABLE ab_predictions")

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ab_variants (
                    variant_code TEXT PRIMARY KEY,
                    model_stage TEXT NOT NULL UNIQUE
                );

                CREATE TABLE IF NOT EXISTS model_deployments (
                    deployment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    variant_code TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    decision_threshold REAL NOT NULL DEFAULT 0.5,
                    FOREIGN KEY (variant_code) REFERENCES ab_variants(variant_code),
                    UNIQUE (variant_code, model_name, model_version, decision_threshold)
                );

                CREATE TABLE IF NOT EXISTS ab_predictions (
                    request_id TEXT PRIMARY KEY,
                    deployment_id INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
                    probability REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    FOREIGN KEY (deployment_id) REFERENCES model_deployments(deployment_id)
                );

                CREATE TABLE IF NOT EXISTS session_features (
                    request_id TEXT PRIMARY KEY,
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
                    FOREIGN KEY (request_id) REFERENCES ab_predictions(request_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS ab_feedback (
                    request_id TEXT PRIMARY KEY,
                    actual_revenue INTEGER NOT NULL CHECK (actual_revenue IN (0, 1)),
                    net_profit_usd REAL NOT NULL,
                    feedback_utc TEXT NOT NULL,
                    FOREIGN KEY (request_id) REFERENCES ab_predictions(request_id)
                        ON DELETE CASCADE
                );

                CREATE VIEW IF NOT EXISTS v_ab_predictions_flat AS
                SELECT
                    p.request_id,
                    p.timestamp_utc,
                    p.user_id,
                    v.variant_code AS model_variant,
                    v.model_stage,
                    d.model_version,
                    d.decision_threshold,
                    p.prediction,
                    p.probability,
                    CASE WHEN p.prediction = 1 THEN 1 ELSE 0 END AS offer_shown,
                    p.latency_ms,
                    f.actual_revenue,
                    f.net_profit_usd,
                    json_object(
                        'Administrative', sf.administrative,
                        'Administrative_Duration', sf.administrative_duration,
                        'Informational', sf.informational,
                        'Informational_Duration', sf.informational_duration,
                        'ProductRelated', sf.product_related,
                        'ProductRelated_Duration', sf.product_related_duration,
                        'BounceRates', sf.bounce_rates,
                        'ExitRates', sf.exit_rates,
                        'PageValues', sf.page_values,
                        'SpecialDay', sf.special_day,
                        'OperatingSystems', sf.operating_systems,
                        'Browser', sf.browser,
                        'Region', sf.region,
                        'TrafficType', sf.traffic_type,
                        'Weekend', sf.weekend,
                        'VisitorType', sf.visitor_type
                    ) AS input_features
                FROM ab_predictions p
                JOIN model_deployments d ON p.deployment_id = d.deployment_id
                JOIN ab_variants v ON d.variant_code = v.variant_code
                JOIN session_features sf ON p.request_id = sf.request_id
                LEFT JOIN ab_feedback f ON p.request_id = f.request_id;
                """
            )
            conn.executemany(
                "INSERT OR IGNORE INTO ab_variants (variant_code, model_stage) VALUES (?, ?)",
                [("A", "Production"), ("B", "Staging")],
            )
            conn.commit()

        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def _get_or_create_deployment_id(
        self,
        conn: sqlite3.Connection,
        variant_code: str,
        model_stage: str,
        model_name: str,
        model_version: str,
        decision_threshold: float,
    ) -> int:
        conn.execute(
            "INSERT OR IGNORE INTO ab_variants (variant_code, model_stage) VALUES (?, ?)",
            (variant_code, model_stage),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO model_deployments (
                variant_code, model_name, model_version, decision_threshold
            ) VALUES (?, ?, ?, ?)
            """,
            (variant_code, model_name, model_version, decision_threshold),
        )
        row = conn.execute(
            """
            SELECT deployment_id FROM model_deployments
            WHERE variant_code = ? AND model_name = ?
              AND model_version = ? AND decision_threshold = ?
            """,
            (variant_code, model_name, model_version, decision_threshold),
        ).fetchone()
        return int(row[0])

    def log_prediction(self, record: dict[str, Any]) -> None:
        feat = (
            json.loads(record["input_features"])
            if isinstance(record["input_features"], str)
            else record["input_features"]
        )
        with self._lock:
            with self._connect() as conn:
                deployment_id = self._get_or_create_deployment_id(
                    conn=conn,
                    variant_code=record["model_variant"],
                    model_stage=record["model_stage"],
                    model_name=record.get("model_name", MLFLOW_REGISTERED_MODEL_NAME),
                    model_version=str(record["model_version"]),
                    decision_threshold=float(record["decision_threshold"]),
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO ab_predictions (
                        request_id, deployment_id, timestamp_utc, user_id,
                        prediction, probability, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["request_id"],
                        deployment_id,
                        record["timestamp_utc"],
                        record["user_id"],
                        int(record["prediction"]),
                        float(record["probability"]),
                        float(record["latency_ms"]),
                    ),
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO session_features (
                        request_id, administrative, administrative_duration,
                        informational, informational_duration,
                        product_related, product_related_duration,
                        bounce_rates, exit_rates, page_values, special_day,
                        operating_systems, browser, region, traffic_type,
                        weekend, visitor_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["request_id"],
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
                        "SELECT prediction FROM ab_predictions WHERE request_id = ?",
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
                        INSERT OR REPLACE INTO ab_feedback (
                            request_id, actual_revenue, net_profit_usd, feedback_utc
                        ) VALUES (?, ?, ?, ?)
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
        """Clear prediction and feedback logs before starting a fresh A/B experiment."""
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM ab_feedback")
                conn.execute("DELETE FROM session_features")
                conn.execute("DELETE FROM ab_predictions")
                conn.execute("DELETE FROM model_deployments")
                conn.commit()
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT d.variant_code, d.model_version, COUNT(p.request_id),
                       AVG(p.latency_ms), COUNT(f.request_id)
                FROM ab_predictions p
                JOIN model_deployments d ON p.deployment_id = d.deployment_id
                LEFT JOIN ab_feedback f ON p.request_id = f.request_id
                GROUP BY d.variant_code, d.model_version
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
