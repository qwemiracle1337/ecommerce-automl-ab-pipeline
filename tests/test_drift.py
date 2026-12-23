"""Unit tests for PSI and KS-test drift monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.drift import compute_psi, evaluate_drift


def test_compute_psi_identical_distributions_is_near_zero():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=10.0, scale=2.0, size=2000)
    cur = rng.normal(loc=10.0, scale=2.0, size=2000)
    psi = compute_psi(ref, cur)
    assert psi < 0.05


def test_compute_psi_shifted_distribution_exceeds_threshold():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=10.0, scale=2.0, size=2000)
    cur = rng.normal(loc=14.0, scale=2.5, size=2000)
    psi = compute_psi(ref, cur)
    assert psi > 0.20


def test_evaluate_drift_detects_shift_and_ignores_stable_data():
    rng = np.random.default_rng(7)
    cols = ["PageValues", "ProductRelated", "BounceRates"]
    ref = pd.DataFrame(
        {
            "PageValues": rng.exponential(5.0, 1500),
            "ProductRelated": rng.poisson(20, 1500),
            "BounceRates": rng.uniform(0.0, 0.05, 1500),
        }
    )
    stable = pd.DataFrame(
        {
            "PageValues": rng.exponential(5.0, 1500),
            "ProductRelated": rng.poisson(20, 1500),
            "BounceRates": rng.uniform(0.0, 0.05, 1500),
        }
    )
    drifted = pd.DataFrame(
        {
            "PageValues": rng.exponential(15.0, 1500),
            "ProductRelated": rng.poisson(45, 1500),
            "BounceRates": rng.uniform(0.0, 0.02, 1500),
        }
    )

    rep_stable = evaluate_drift(ref, stable, features=cols, psi_threshold=0.20)
    assert rep_stable["drift_detected"] is False
    assert rep_stable["max_psi"] < 0.20

    rep_drifted = evaluate_drift(ref, drifted, features=cols, psi_threshold=0.20)
    assert rep_drifted["drift_detected"] is True
    assert rep_drifted["max_psi"] > 0.20
    assert "ProductRelated" in rep_drifted["drifted_features_psi"]
