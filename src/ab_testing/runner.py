"""Orchestration entrypoint for A/B test analysis, reporting, charting, and promotion."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.ab_testing.plotting import generate_ab_charts, generate_drift_chart
from src.ab_testing.promotion import promote_staging_to_production
from src.ab_testing.stats import evaluate_ab_dataframe
from src.config import AB_ALPHA, AB_LOG_CSV, DOCS_IMAGES_DIR, REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_ab_analysis(
    log_csv: Path = AB_LOG_CSV,
    auto_promote: bool = True,
) -> dict[str, Any]:
    """Run full A/B evaluation, save JSON report + charts, and optionally promote."""
    df = pd.read_csv(log_csv)
    report = evaluate_ab_dataframe(df, alpha=AB_ALPHA)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_json = REPORTS_DIR / "ab_test_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    generate_drift_chart(DOCS_IMAGES_DIR)
    generate_ab_charts(df, report, DOCS_IMAGES_DIR)

    promoted = False
    if auto_promote and report["decision"]["promote_b_to_production"]:
        promote_staging_to_production(report["variant_b"]["model_version"], report)
        promoted = True

    report["decision"]["promoted_in_mlflow"] = promoted
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(
        "A/B analysis saved to %s | Promote=%s | Profit lift=+%.2f%% | p_rev=%.2e",
        report_json,
        report["decision"]["promote_b_to_production"],
        report["deltas_b_vs_a"]["profit_lift_pct"],
        report["statistical_tests"]["welch_ttest_revenue_impact"]["p_value"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze A/B test logs and promote winner.")
    parser.add_argument("--log-csv", type=Path, default=AB_LOG_CSV)
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()
    report = run_ab_analysis(log_csv=args.log_csv, auto_promote=not args.no_promote)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
