"""SQLAlchemy (PostgreSQL 16 / SQLite) 3NF repository + flat CSV export for A/B logs."""

from __future__ import annotations

import csv
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Engine

from src.config import AB_LOG_CSV, DATABASE_URL, MLFLOW_REGISTERED_MODEL_NAME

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


def _build_metadata() -> tuple[MetaData, dict[str, Table]]:
    """Define the 5-table 3NF relational schema in SQLAlchemy Core."""
    md = MetaData()

    users = Table(
        "users",
        md,
        Column("user_id", Text, primary_key=True),
        Column("first_seen_utc", Text, nullable=False),
    )

    user_sessions = Table(
        "user_sessions",
        md,
        Column("session_id", Text, primary_key=True),
        Column("user_id", Text, ForeignKey("users.user_id"), nullable=False),
        Column("captured_at_utc", Text, nullable=False),
        Column("administrative", Integer, nullable=False),
        Column("administrative_duration", Float, nullable=False),
        Column("informational", Integer, nullable=False),
        Column("informational_duration", Float, nullable=False),
        Column("product_related", Integer, nullable=False),
        Column("product_related_duration", Float, nullable=False),
        Column("bounce_rates", Float, nullable=False),
        Column("exit_rates", Float, nullable=False),
        Column("page_values", Float, nullable=False),
        Column("special_day", Float, nullable=False),
        Column("operating_systems", Integer, nullable=False),
        Column("browser", Integer, nullable=False),
        Column("region", Integer, nullable=False),
        Column("traffic_type", Integer, nullable=False),
        Column("weekend", Integer, CheckConstraint("weekend IN (0, 1)"), nullable=False),
        Column("visitor_type", Text, nullable=False),
    )

    model_deployments = Table(
        "model_deployments",
        md,
        Column("deployment_id", Integer, primary_key=True, autoincrement=True),
        Column("model_name", Text, nullable=False),
        Column("model_version", Text, nullable=False),
        Column("model_stage", Text, nullable=False),
        Column("decision_threshold", Float, nullable=False, server_default=text("0.5")),
        Column("loaded_at_utc", Text, nullable=False),
        UniqueConstraint(
            "model_name",
            "model_version",
            "model_stage",
            "decision_threshold",
            name="uq_model_deployment",
        ),
    )

    predictions = Table(
        "predictions",
        md,
        Column("request_id", Text, primary_key=True),
        Column("session_id", Text, ForeignKey("user_sessions.session_id"), nullable=False),
        Column(
            "deployment_id",
            Integer,
            ForeignKey("model_deployments.deployment_id"),
            nullable=False,
        ),
        Column("variant_code", Text, CheckConstraint("variant_code IN ('A', 'B')"), nullable=False),
        Column("timestamp_utc", Text, nullable=False),
        Column("prediction", Integer, CheckConstraint("prediction IN (0, 1)"), nullable=False),
        Column("probability", Float, nullable=False),
        Column("latency_ms", Float, nullable=False),
    )

    purchase_feedback = Table(
        "purchase_feedback",
        md,
        Column("feedback_id", Integer, primary_key=True, autoincrement=True),
        Column(
            "request_id",
            Text,
            ForeignKey("predictions.request_id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        Column(
            "actual_revenue",
            Integer,
            CheckConstraint("actual_revenue IN (0, 1)"),
            nullable=False,
        ),
        Column("net_profit_usd", Float, nullable=False),
        Column("feedback_utc", Text, nullable=False),
    )

    tables = {
        "users": users,
        "user_sessions": user_sessions,
        "model_deployments": model_deployments,
        "predictions": predictions,
        "purchase_feedback": purchase_feedback,
    }
    return md, tables


class ABLogRepository:
    """Thread-safe 3NF persistence layer supporting PostgreSQL 16 (prod) and SQLite (tests)."""

    def __init__(
        self,
        database_url: str | None = None,
        db_path: Path | None = None,
        csv_path: Path = AB_LOG_CSV,
    ) -> None:
        if database_url is not None:
            self.database_url = database_url
        elif db_path is not None:
            p = Path(db_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.database_url = f"sqlite:///{p.as_posix()}"
        else:
            self.database_url = DATABASE_URL
            if self.database_url.startswith("sqlite:///"):
                Path(self.database_url.removeprefix("sqlite:///")).parent.mkdir(
                    parents=True, exist_ok=True
                )

        self.csv_path = Path(csv_path)
        self._lock = threading.Lock()
        self.engine: Engine = self._create_engine()
        self.metadata, self.tables = _build_metadata()
        self._init_storage()

    def _create_engine(self) -> Engine:
        is_sqlite = self.database_url.startswith("sqlite")
        connect_args = {"check_same_thread": False} if is_sqlite else {}
        engine = create_engine(
            self.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        if is_sqlite:

            @event.listens_for(engine, "connect")
            def _enable_sqlite_fk(dbapi_conn: Any, _: Any) -> None:
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys = ON")
                cur.close()

        return engine

    def _init_storage(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        is_pg = self.engine.dialect.name == "postgresql"

        with self.engine.begin() as conn:
            existing = set(inspect(conn).get_table_names())
            if existing & {"ab_predictions", "ab_variants", "session_features"}:
                conn.execute(text("DROP VIEW IF EXISTS v_ab_predictions_flat"))
                for legacy in (
                    "ab_feedback",
                    "session_features",
                    "ab_predictions",
                    "model_deployments",
                    "ab_variants",
                ):
                    conn.execute(text(f"DROP TABLE IF EXISTS {legacy}"))

            self.metadata.create_all(conn)

            json_fn = "json_build_object" if is_pg else "json_object"
            view_prefix = "CREATE OR REPLACE VIEW" if is_pg else "CREATE VIEW IF NOT EXISTS"
            conn.execute(
                text(
                    f"""
                    {view_prefix} v_ab_predictions_flat AS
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
                        {json_fn}(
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
                    LEFT JOIN purchase_feedback f ON p.request_id = f.request_id
                    """
                )
            )

        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def _get_or_create_deployment_id(
        self,
        conn: Any,
        model_name: str,
        model_version: str,
        model_stage: str,
        decision_threshold: float,
        timestamp_utc: str,
    ) -> int:
        conn.execute(
            text(
                """
                INSERT INTO model_deployments (
                    model_name, model_version, model_stage, decision_threshold, loaded_at_utc
                ) VALUES (:model_name, :model_version, :model_stage, :decision_threshold, :ts)
                ON CONFLICT (model_name, model_version, model_stage, decision_threshold)
                DO NOTHING
                """
            ),
            {
                "model_name": model_name,
                "model_version": model_version,
                "model_stage": model_stage,
                "decision_threshold": decision_threshold,
                "ts": timestamp_utc,
            },
        )
        row = conn.execute(
            text(
                """
                SELECT deployment_id FROM model_deployments
                WHERE model_name = :model_name
                  AND model_version = :model_version
                  AND model_stage = :model_stage
                  AND decision_threshold = :decision_threshold
                """
            ),
            {
                "model_name": model_name,
                "model_version": model_version,
                "model_stage": model_stage,
                "decision_threshold": decision_threshold,
            },
        ).fetchone()
        return int(row[0])

    def save_prediction(self, record: dict[str, Any]) -> None:
        feat = (
            json.loads(record["input_features"])
            if isinstance(record["input_features"], str)
            else record["input_features"]
        )
        session_id = record.get("session_id") or str(uuid.uuid4())
        ts_utc = record["timestamp_utc"]

        with self._lock:
            with self.engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO users (user_id, first_seen_utc)
                        VALUES (:user_id, :ts)
                        ON CONFLICT (user_id) DO NOTHING
                        """
                    ),
                    {"user_id": record["user_id"], "ts": ts_utc},
                )
                conn.execute(
                    text(
                        """
                        INSERT INTO user_sessions (
                            session_id, user_id, captured_at_utc,
                            administrative, administrative_duration,
                            informational, informational_duration,
                            product_related, product_related_duration,
                            bounce_rates, exit_rates, page_values, special_day,
                            operating_systems, browser, region, traffic_type,
                            weekend, visitor_type
                        ) VALUES (
                            :session_id, :user_id, :ts,
                            :administrative, :administrative_duration,
                            :informational, :informational_duration,
                            :product_related, :product_related_duration,
                            :bounce_rates, :exit_rates, :page_values, :special_day,
                            :operating_systems, :browser, :region, :traffic_type,
                            :weekend, :visitor_type
                        )
                        ON CONFLICT (session_id) DO NOTHING
                        """
                    ),
                    {
                        "session_id": session_id,
                        "user_id": record["user_id"],
                        "ts": ts_utc,
                        "administrative": int(feat["Administrative"]),
                        "administrative_duration": float(feat["Administrative_Duration"]),
                        "informational": int(feat["Informational"]),
                        "informational_duration": float(feat["Informational_Duration"]),
                        "product_related": int(feat["ProductRelated"]),
                        "product_related_duration": float(feat["ProductRelated_Duration"]),
                        "bounce_rates": float(feat["BounceRates"]),
                        "exit_rates": float(feat["ExitRates"]),
                        "page_values": float(feat["PageValues"]),
                        "special_day": float(feat["SpecialDay"]),
                        "operating_systems": int(feat["OperatingSystems"]),
                        "browser": int(feat["Browser"]),
                        "region": int(feat["Region"]),
                        "traffic_type": int(feat["TrafficType"]),
                        "weekend": int(feat["Weekend"]),
                        "visitor_type": str(feat["VisitorType"]),
                    },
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
                    text(
                        """
                        INSERT INTO predictions (
                            request_id, session_id, deployment_id, variant_code,
                            timestamp_utc, prediction, probability, latency_ms
                        ) VALUES (
                            :request_id, :session_id, :deployment_id, :variant_code,
                            :ts, :prediction, :probability, :latency_ms
                        )
                        ON CONFLICT (request_id) DO UPDATE SET
                            prediction = excluded.prediction,
                            probability = excluded.probability,
                            latency_ms = excluded.latency_ms
                        """
                    ),
                    {
                        "request_id": record["request_id"],
                        "session_id": session_id,
                        "deployment_id": deployment_id,
                        "variant_code": record["model_variant"],
                        "ts": ts_utc,
                        "prediction": int(record["prediction"]),
                        "probability": float(record["probability"]),
                        "latency_ms": float(record["latency_ms"]),
                    },
                )

            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([record.get(col, "") for col in CSV_COLUMNS])

    def get_predictions_by_ids(self, request_ids: list[str]) -> dict[str, int]:
        """Fetch stored binary predictions for a batch of request_ids."""
        if not request_ids:
            return {}
        params = {f"id_{i}": rid for i, rid in enumerate(request_ids)}
        placeholders = ", ".join(f":id_{i}" for i in range(len(request_ids)))
        with self._lock, self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"SELECT request_id, prediction FROM predictions "
                    f"WHERE request_id IN ({placeholders})"
                ),
                params,
            ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def save_feedback_batch(self, rows: list[tuple[str, int, float]]) -> int:
        """Persist (request_id, actual_revenue, net_profit_usd) rows and sync flat CSV."""
        if not rows:
            return 0
        now_utc = datetime.now(timezone.utc).isoformat()
        payload = [
            {
                "request_id": req_id,
                "actual_revenue": actual,
                "net_profit_usd": profit,
                "feedback_utc": now_utc,
            }
            for req_id, actual, profit in rows
        ]
        with self._lock:
            with self.engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO purchase_feedback (
                            request_id, actual_revenue, net_profit_usd, feedback_utc
                        ) VALUES (
                            :request_id, :actual_revenue, :net_profit_usd, :feedback_utc
                        )
                        ON CONFLICT (request_id) DO UPDATE SET
                            actual_revenue = excluded.actual_revenue,
                            net_profit_usd = excluded.net_profit_usd,
                            feedback_utc = excluded.feedback_utc
                        """
                    ),
                    payload,
                )
                df = pd.read_sql_query(
                    text("SELECT * FROM v_ab_predictions_flat ORDER BY timestamp_utc"), conn
                )
                df.to_csv(self.csv_path, index=False)
        return len(rows)

    def reset(self) -> None:
        """Clear all experiment records and recreate empty flat CSV."""
        with self._lock:
            with self.engine.begin() as conn:
                for tbl in (
                    "purchase_feedback",
                    "predictions",
                    "user_sessions",
                    "users",
                    "model_deployments",
                ):
                    conn.execute(text(f"DELETE FROM {tbl}"))
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def get_variant_summary(self) -> list[dict[str, Any]]:
        with self._lock, self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT p.variant_code, d.model_version, COUNT(p.request_id),
                           AVG(p.latency_ms), COUNT(f.feedback_id)
                    FROM predictions p
                    JOIN model_deployments d ON p.deployment_id = d.deployment_id
                    LEFT JOIN purchase_feedback f ON p.request_id = f.request_id
                    GROUP BY p.variant_code, d.model_version
                    """
                )
            ).fetchall()
        return [
            {
                "variant": r[0],
                "version": r[1],
                "requests": r[2],
                "avg_latency_ms": round(float(r[3] or 0.0), 3),
                "with_feedback": int(r[4] or 0),
            }
            for r in rows
        ]
