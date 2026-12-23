"""SQLite (3NF) + flat CSV repository for A/B predictions and purchase feedback."""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import AB_LOG_CSV, AB_LOG_DB, MLFLOW_REGISTERED_MODEL_NAME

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


class ABLogRepository:
    """Thread-safe persistence layer backed by 3NF SQLite tables and flat CSV export.

    Tables in ab_logs.db (PRAGMA foreign_keys = ON):
      - users(user_id PK, first_seen_utc)
      - user_sessions(session_id PK, user_id FK, captured_at_utc, 16 atomic feature columns)
      - model_deployments(deployment_id PK, model_name, model_version, model_stage,
                          decision_threshold, loaded_at_utc)
      - predictions(request_id PK, session_id FK, deployment_id FK, variant_code,
                    timestamp_utc, prediction, probability, latency_ms)
      - purchase_feedback(feedback_id PK, request_id FK UNIQUE, actual_revenue,
                          net_profit_usd, feedback_utc)
      - v_ab_predictions_flat (SQL VIEW joining all 5 tables)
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

    def save_prediction(self, record: dict[str, Any]) -> None:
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

    def get_predictions_by_ids(self, request_ids: list[str]) -> dict[str, int]:
        """Fetch stored binary predictions for a batch of request_ids."""
        if not request_ids:
            return {}
        placeholders = ",".join("?" for _ in request_ids)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT request_id, prediction FROM predictions "
                f"WHERE request_id IN ({placeholders})",
                request_ids,
            ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def save_feedback_batch(self, rows: list[tuple[str, int, float]]) -> int:
        """Persist (request_id, actual_revenue, net_profit_usd) rows and sync flat CSV."""
        if not rows:
            return 0
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT INTO purchase_feedback (
                        request_id, actual_revenue, net_profit_usd, feedback_utc
                    ) VALUES (?, ?, ?, ?)
                    ON CONFLICT(request_id) DO UPDATE SET
                        actual_revenue = excluded.actual_revenue,
                        net_profit_usd = excluded.net_profit_usd,
                        feedback_utc = excluded.feedback_utc
                    """,
                    [(req_id, actual, profit, now_utc) for req_id, actual, profit in rows],
                )
                conn.commit()

                df = pd.read_sql_query(
                    "SELECT * FROM v_ab_predictions_flat ORDER BY timestamp_utc", conn
                )
                df.to_csv(self.csv_path, index=False)
        return len(rows)

    def reset(self) -> None:
        """Clear all experiment records and recreate empty flat CSV."""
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

    def get_variant_summary(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.variant_code, d.model_version, COUNT(p.request_id),
                       AVG(p.latency_ms), COUNT(f.feedback_id)
                FROM predictions p
                JOIN model_deployments d ON p.deployment_id = d.deployment_id
                LEFT JOIN purchase_feedback f ON p.request_id = f.request_id
                GROUP BY p.variant_code, d.model_version
                """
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
