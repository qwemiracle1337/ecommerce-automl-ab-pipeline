"""Centralized configuration loaded from environment variables (.env)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"
REPORTS_DIR = ROOT_DIR / "reports"
DOCS_IMAGES_DIR = ROOT_DIR / "docs" / "images"

RAW_CSV_PATH = DATA_RAW_DIR / "online_shoppers_intention.csv"
REFERENCE_TRAIN_PATH = DATA_PROCESSED_DIR / "reference_train.csv"
NO_DRIFT_BATCH_PATH = DATA_PROCESSED_DIR / "batch_no_drift.csv"
DRIFT_TRAIN_BATCH_PATH = DATA_PROCESSED_DIR / "batch_drift_train.csv"
AB_HOLDOUT_PATH = DATA_PROCESSED_DIR / "ab_holdout.csv"

UCI_DATASET_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)

# Raw input schema (Month is excluded from model features and used only for seasonal splits)
TARGET_COL = "Revenue"
RAW_NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Weekend",
]
# OperatingSystems, Browser, Region, TrafficType are nominal categorical IDs, not ordinal numbers
RAW_CATEGORICAL_FEATURES = [
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]
FEATURE_COLUMNS = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

# Engineered numeric features added identically at train and inference time (src/features.py)
ENGINEERED_NUMERIC_FEATURES = [
    "has_page_values",
    "log_page_values",
    "log_product_duration",
    "log_admin_duration",
    "log_info_duration",
    "total_pages",
    "total_duration",
    "product_page_share",
    "avg_time_per_product_page",
    "bounce_to_exit_ratio",
]
MODEL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
MODEL_CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES
MODEL_FEATURE_COLUMNS = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

DRIFT_MONITORED_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

# MLflow settings
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "ecommerce-purchase-automl")
MLFLOW_REGISTERED_MODEL_NAME = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "ecommerce-purchase-model")

# Drift monitoring settings
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.20"))
KS_ALPHA = float(os.getenv("KS_ALPHA", "0.05"))
DRIFT_BATCH_MODE = os.getenv("DRIFT_BATCH_MODE", "drift")

# AutoML settings
AUTOML_SORT_METRIC = os.getenv("AUTOML_SORT_METRIC", "F1")
AUTOML_CV_FOLDS = int(os.getenv("AUTOML_CV_FOLDS", "5"))
AUTOML_INCLUDE_MODELS = [
    m.strip()
    for m in os.getenv("AUTOML_INCLUDE_MODELS", "lr,rf,et,gbc,lightgbm,ada").split(",")
    if m.strip()
]
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

# FastAPI A/B router settings
ROUTER_URL = os.getenv("ROUTER_URL", "http://localhost:8000")
TRAFFIC_B_PERCENT = int(os.getenv("TRAFFIC_B_PERCENT", "30"))
ROUTING_MODE = os.getenv("ROUTING_MODE", "deterministic")
AB_LOG_CSV = ROOT_DIR / os.getenv("AB_LOG_CSV", "logs/ab_predictions.csv")
AB_LOG_DB = ROOT_DIR / os.getenv("AB_LOG_DB", "logs/ab_logs.db")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{AB_LOG_DB.as_posix()}")

# Incremental campaign unit economics (configurable business assumptions, USD)
ORDER_MARGIN_USD = float(os.getenv("ORDER_MARGIN_USD", "45.0"))
CAMPAIGN_UPLIFT = float(os.getenv("CAMPAIGN_UPLIFT", "0.15"))
CONTACT_COST_USD = float(os.getenv("CONTACT_COST_USD", "1.50"))
INCREMENTAL_TP_VALUE_USD = ORDER_MARGIN_USD * CAMPAIGN_UPLIFT
AB_ALPHA = float(os.getenv("AB_ALPHA", "0.05"))
