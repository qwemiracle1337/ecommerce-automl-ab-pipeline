"""Unit tests for the FastAPI A/B router (routing, dynamic traffic, logging, feedback)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.infrastructure.mlflow_loader import LoadedModel, MLflowModelLoader
from app.main import create_app
from app.repositories.ab_log_repository import ABLogRepository
from app.services.ab_router_service import ABRouterService


class DummyModel:
    """Minimal scikit-learn compatible stub for router tests."""

    def __init__(self, prob_value: float) -> None:
        self.prob_value = prob_value

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), int(self.prob_value >= 0.5))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1 = np.full(len(X), self.prob_value)
        return np.column_stack([1.0 - p1, p1])


SAMPLE_FEATURES = {
    "Administrative": 2,
    "Administrative_Duration": 45.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 28,
    "ProductRelated_Duration": 950.0,
    "BounceRates": 0.01,
    "ExitRates": 0.02,
    "PageValues": 14.5,
    "SpecialDay": 0.0,
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "Weekend": 0,
    "VisitorType": "Returning_Visitor",
}


def test_router_dynamic_traffic_and_logging(tmp_path: Path):
    repo = ABLogRepository(
        db_path=tmp_path / "test_ab.db",
        csv_path=tmp_path / "test_ab.csv",
    )
    service = ABRouterService(
        repository=repo,
        model_loader=MLflowModelLoader(),
        traffic_b_percent=50,
        routing_mode="deterministic",
    )
    service.model_a = LoadedModel(model=DummyModel(0.2), stage="Production", version="1")
    service.model_b = LoadedModel(model=DummyModel(0.8), stage="Staging", version="2")

    client = TestClient(create_app(service=service))

    # Check health
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["model_a"]["version"] == "1"
    assert h.json()["model_b"]["version"] == "2"

    # Dynamically update traffic to 100% B, then 0% B
    r_100 = client.post("/traffic", json={"traffic_b_percent": 100})
    assert r_100.status_code == 200
    assert r_100.json()["traffic_b_percent"] == 100

    p_b = client.post("/predict", json={"user_id": "u1", "features": SAMPLE_FEATURES})
    assert p_b.status_code == 200
    body_b = p_b.json()
    assert body_b["model_variant"] == "B"
    assert body_b["prediction"] == 1
    assert body_b["offer_shown"] is True

    r_0 = client.post("/traffic", json={"traffic_b_percent": 0})
    assert r_0.status_code == 200
    p_a = client.post("/predict", json={"user_id": "u2", "features": SAMPLE_FEATURES})
    assert p_a.status_code == 200
    body_a = p_a.json()
    assert body_a["model_variant"] == "A"
    assert body_a["prediction"] == 0

    # Attach feedback and verify CSV log persistence
    fb = client.post(
        "/feedback/batch",
        json={
            "items": [
                {"request_id": body_b["request_id"], "actual_revenue": 1},
                {"request_id": body_a["request_id"], "actual_revenue": 0},
            ]
        },
    )
    assert fb.status_code == 200
    assert fb.json()["updated"] == 2

    df = pd.read_csv(tmp_path / "test_ab.csv")
    assert len(df) == 2
    assert set(df["model_variant"]) == {"A", "B"}
    # Incremental TP value = $45 * 0.15 - $1.50 = $5.25
    assert df.loc[df["model_variant"] == "B", "net_profit_usd"].iloc[0] == 5.25

    # Verify 3NF domain SQLite tables, atomic user_sessions features, and flat SQL view
    with sqlite3.connect(tmp_path / "test_ab.db") as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        assert {
            "users",
            "user_sessions",
            "model_deployments",
            "predictions",
            "purchase_feedback",
            "v_ab_predictions_flat",
        }.issubset(tables)
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM user_sessions").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM model_deployments").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM purchase_feedback").fetchone()[0] == 2
        pv = conn.execute(
            """
            SELECT s.page_values
            FROM predictions p
            JOIN user_sessions s ON p.session_id = s.session_id
            WHERE p.request_id = ?
            """,
            (body_b["request_id"],),
        ).fetchone()[0]
        assert pv == 14.5
