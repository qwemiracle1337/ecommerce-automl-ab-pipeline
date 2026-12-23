"""Live A/B traffic simulator streaming unseen Peak Season sessions through FastAPI router."""

from __future__ import annotations

import argparse
import logging
import time

import httpx
import pandas as pd

from src.config import AB_HOLDOUT_PATH, FEATURE_COLUMNS, ROUTER_URL, TARGET_COL

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_ab_simulation(
    router_url: str = ROUTER_URL,
    holdout_path=AB_HOLDOUT_PATH,
    max_requests: int | None = None,
    canary_share: float = 0.20,
) -> dict[str, object]:
    """Stream holdout sessions through FastAPI router with dynamic 70/30 -> 50/50 ramp-up."""
    df = pd.read_csv(holdout_path)
    if max_requests is not None:
        df = df.head(max_requests).copy()

    base = router_url.rstrip("/")
    n_total = len(df)
    n_canary = int(n_total * canary_share)

    with httpx.Client(timeout=30.0) as client:
        # Ensure fresh model slots and clean log table for the experiment
        client.post(f"{base}/webhook/reload").raise_for_status()
        health = client.get(f"{base}/health").json()
        logger.info("Router health before A/B test: %s", health)
        if not (health["model_a"]["loaded"] and health["model_b"]["loaded"]):
            raise RuntimeError(
                f"Both Production (A) and Staging (B) models must be loaded. Got: {health}"
            )

        client.post(f"{base}/logs/reset").raise_for_status()

        # Phase 1: Canary split 70/30 (A=70%, B=30%)
        resp_70 = client.post(
            f"{base}/traffic", json={"traffic_b_percent": 30, "routing_mode": "deterministic"}
        )
        resp_70.raise_for_status()
        logger.info("Phase 1 (canary %d reqs): traffic=%s", n_canary, resp_70.json())

        feedback_items: list[dict[str, object]] = []
        counts_phase1 = {"A": 0, "B": 0}
        counts_phase2 = {"A": 0, "B": 0}
        t_start = time.perf_counter()

        for idx, row in df.iterrows():
            if idx == n_canary:
                # Phase 2: Dynamic switch to balanced 50/50 without restarting router
                resp_50 = client.post(
                    f"{base}/traffic",
                    json={"traffic_b_percent": 50, "routing_mode": "deterministic"},
                )
                resp_50.raise_for_status()
                logger.info(
                    "Phase 2 (main %d reqs): dynamically switched traffic=%s",
                    n_total - n_canary,
                    resp_50.json(),
                )

            features = {col: row[col] for col in FEATURE_COLUMNS}
            payload = {"user_id": f"shopper_{idx:05d}", "features": features}
            pred_resp = client.post(f"{base}/predict", json=payload)
            pred_resp.raise_for_status()
            body = pred_resp.json()

            variant = body["model_variant"]
            if idx < n_canary:
                counts_phase1[variant] += 1
            else:
                counts_phase2[variant] += 1

            feedback_items.append(
                {
                    "request_id": body["request_id"],
                    "actual_revenue": int(row[TARGET_COL]),
                }
            )

            if (idx + 1) % 500 == 0 or (idx + 1) == n_total:
                logger.info("Sent %d / %d requests...", idx + 1, n_total)

        # Wait briefly for FastAPI BackgroundTasks to flush final writes, then submit ground truth
        time.sleep(1.0)
        batch_size = 500
        total_updated = 0
        for start in range(0, len(feedback_items), batch_size):
            chunk = feedback_items[start : start + batch_size]
            fb_resp = client.post(f"{base}/feedback/batch", json={"items": chunk})
            fb_resp.raise_for_status()
            total_updated += fb_resp.json()["updated"]

        elapsed = round(time.perf_counter() - t_start, 2)
        stats = client.get(f"{base}/stats").json()

    summary = {
        "total_requests": n_total,
        "feedback_updated": total_updated,
        "elapsed_sec": elapsed,
        "phase1_70_30_counts": counts_phase1,
        "phase2_50_50_counts": counts_phase2,
        "router_stats": stats,
    }
    logger.info("A/B simulation complete in %.2fs: %s", elapsed, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live A/B traffic simulation.")
    parser.add_argument("--router-url", default=ROUTER_URL)
    parser.add_argument("--max-requests", type=int, default=None)
    args = parser.parse_args()
    run_ab_simulation(router_url=args.router_url, max_requests=args.max_requests)


if __name__ == "__main__":
    main()
