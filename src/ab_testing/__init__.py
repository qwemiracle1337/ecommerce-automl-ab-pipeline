"""Modular A/B test evaluation package (metrics, statistics, plotting, promotion, runner)."""

from src.ab_testing.metrics import compute_variant_metrics
from src.ab_testing.runner import run_ab_analysis
from src.ab_testing.stats import evaluate_ab_dataframe

__all__ = ["compute_variant_metrics", "evaluate_ab_dataframe", "run_ab_analysis"]
