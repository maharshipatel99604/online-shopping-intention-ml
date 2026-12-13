"""Shared constants, schema definitions, and utility functions for the ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Project directory layout
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

RAW_DATA_PATH: Path = RAW_DATA_DIR / "online_shopping_intention_synthetic.csv"
CLEAN_DATA_PATH: Path = PROCESSED_DATA_DIR / "online_shopping_intention_clean.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
FINAL_PIPELINE_PATH: Path = MODELS_DIR / "final_pipeline.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
EXPERIMENT_LOG_PATH: Path = REPORTS_DIR / "experiment_log.csv"
MODEL_COMPARISON_PATH: Path = REPORTS_DIR / "model_comparison.csv"
ERROR_ANALYSIS_PATH: Path = REPORTS_DIR / "error_analysis_summary.json"
DATA_QUALITY_REPORT_PATH: Path = REPORTS_DIR / "data_quality_report.json"

DOCS_DIR: Path = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Reproducibility constants
RANDOM_SEED: int = 42
BASE_UNIQUE_RECORDS: int = 11000
DUPLICATE_RECORDS_COUNT: int = 45
TRAIN_RECORDS_COUNT: int = 10000
TEST_RECORDS_COUNT: int = 1000
TEST_SIZE: int = 1000
DECISION_THRESHOLD: float = 0.50
CV_FOLDS: int = 5


# Column and schema definitions
ID_COL: str = "synthetic_customer_id"
TARGET_COL: str = "purchase_intention"
TARGET_CLASSES: List[str] = ["Low", "High"]
TARGET_MAP: Dict[str, int] = {"Low": 0, "High": 1}
INVERSE_TARGET_MAP: Dict[int, str] = {0: "Low", 1: "High"}

NUMERICAL_FEATURES: List[str] = [
    "age",
    "previous_online_orders_90d",
    "sessions_last_30_days",
    "average_session_duration_seconds",
    "pages_viewed_per_session",
    "discount_percent_offered",
]

ATTITUDE_RATING_FEATURES: List[str] = [
    "discount_sensitivity",
    "review_influence",
    "payment_trust",
    "delivery_reliability_importance",
    "return_policy_confidence",
    "shipping_cost_sensitivity",
    "website_usability",
    "payment_options_satisfaction",
    "brand_loyalty",
]

ORDINAL_CATEGORICAL_FEATURES: List[str] = [
    "shopping_frequency",
    "monthly_spending_band",
    "cart_abandonment_frequency",
]

ORDINAL_CATEGORIES_MAP: Dict[str, List[str]] = {
    "shopping_frequency": ["Rarely", "Monthly", "Bi-Weekly", "Weekly"],
    "monthly_spending_band": [
        "Low (<₹4,000)",
        "Moderate (₹4,000-₹12,000)",
        "High (₹12,000-₹35,000)",
        "Premium (>₹35,000)",
    ],
    "cart_abandonment_frequency": ["Never", "Rarely", "Sometimes", "Often", "Always"],
}

NOMINAL_CATEGORICAL_FEATURES: List[str] = [
    "region_type",
    "preferred_device",
    "preferred_product_category",
    "sale_event_type",
    "product_novelty",
]

NO_SALE_LABEL: str = "No Sale"

NOMINAL_CATEGORIES_MAP: Dict[str, List[str]] = {
    "region_type": ["Metro", "Urban", "Semi-Urban", "Rural"],
    "preferred_device": ["Mobile", "Desktop", "Tablet"],
    "preferred_product_category": [
        "Electronics",
        "Fashion & Apparel",
        "Home & Kitchen",
        "Beauty & Personal Care",
        "Books & Media",
        "Groceries & Daily Essentials",
    ],
    # Session context: which sale event (if any) was running while the shopper browsed
    "sale_event_type": [NO_SALE_LABEL, "Regular Discount", "Flash Sale", "Festival Sale"],
    # Session context: what kind of product the shopper was looking at
    "product_novelty": ["New Arrival", "Regular Item", "Clearance Item"],
}

BINARY_FEATURES: List[str] = [
    "promotion_seen_in_session",
    "wishlist_usage",
]

BINARY_CATEGORIES_MAP: Dict[str, List[str]] = {
    "promotion_seen_in_session": ["No", "Yes"],
    "wishlist_usage": ["No", "Yes"],
}

# Permitted domain bounds for numerical and rating variables
NUMERICAL_RANGES: Dict[str, Tuple[float, float]] = {
    "age": (18.0, 75.0),
    "previous_online_orders_90d": (0.0, 60.0),
    "sessions_last_30_days": (1.0, 120.0),
    "average_session_duration_seconds": (20.0, 2400.0),
    "pages_viewed_per_session": (1.0, 50.0),
    "discount_percent_offered": (0.0, 70.0),
}

RATING_RANGE: Tuple[int, int] = (1, 5)

ALL_INPUT_FEATURES: List[str] = [
    "age",
    "region_type",
    "preferred_device",
    "preferred_product_category",
    "shopping_frequency",
    "monthly_spending_band",
    "previous_online_orders_90d",
    "sessions_last_30_days",
    "average_session_duration_seconds",
    "pages_viewed_per_session",
    "discount_sensitivity",
    "review_influence",
    "payment_trust",
    "delivery_reliability_importance",
    "return_policy_confidence",
    "shipping_cost_sensitivity",
    "website_usability",
    "payment_options_satisfaction",
    "brand_loyalty",
    "cart_abandonment_frequency",
    "promotion_seen_in_session",
    "wishlist_usage",
    "sale_event_type",
    "product_novelty",
    "discount_percent_offered",
]

EXPECTED_COLUMNS: List[str] = [ID_COL] + ALL_INPUT_FEATURES + [TARGET_COL]

# Engineered feature names created during preprocessing / feature engineering
ENGINEERED_FEATURES: List[str] = [
    "engagement_intensity_index",
    "trust_and_usability_score",
    "price_promo_affinity_score",
    "friction_vulnerability_score",
    "orders_per_session_ratio",
]


def ensure_directories() -> None:
    """Create all required project directories if they do not already exist."""
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        DOCS_DIR,
        NOTEBOOKS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Save a dictionary as a formatted JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: Path) -> Dict[str, Any]:
    """Load a dictionary from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
