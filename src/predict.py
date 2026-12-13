"""Reusable prediction and input validation module for single-profile inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils import (
    ALL_INPUT_FEATURES,
    ATTITUDE_RATING_FEATURES,
    BINARY_CATEGORIES_MAP,
    FINAL_PIPELINE_PATH,
    INVERSE_TARGET_MAP,
    MODEL_METADATA_PATH,
    NOMINAL_CATEGORIES_MAP,
    NO_SALE_LABEL,
    NUMERICAL_RANGES,
    ORDINAL_CATEGORIES_MAP,
    RATING_RANGE,
    load_json,
)

_CACHED_PIPELINE: Optional[Pipeline] = None
_CACHED_PIPELINE_PATH: Optional[Path] = None


def load_saved_pipeline(
    pipeline_path: Optional[Path] = None, force_reload: bool = False
) -> Pipeline:
    """Load the serialized preprocessing-and-classification pipeline from disk."""
    global _CACHED_PIPELINE, _CACHED_PIPELINE_PATH
    target_path = pipeline_path or FINAL_PIPELINE_PATH
    if not target_path.exists():
        raise FileNotFoundError(
            f"Saved model pipeline not found at '{target_path}'. Run training pipeline first."
        )

    if (
        force_reload
        or _CACHED_PIPELINE is None
        or _CACHED_PIPELINE_PATH != target_path
    ):
        _CACHED_PIPELINE = joblib.load(target_path)
        _CACHED_PIPELINE_PATH = target_path

    return _CACHED_PIPELINE


def validate_customer_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Validate all input fields, data types, category names, and numerical/rating ranges.

    Raises ValueError with a descriptive message if any field is missing or invalid.
    """
    if not isinstance(profile, dict):
        raise ValueError("Customer profile must be provided as a dictionary.")

    missing_fields = [f for f in ALL_INPUT_FEATURES if f not in profile]
    if missing_fields:
        raise ValueError(f"Missing required input features: {missing_fields}")

    cleaned_profile: Dict[str, Any] = {}

    # 1. Validate numerical features
    for col, (min_val, max_val) in NUMERICAL_RANGES.items():
        val = profile[col]
        if val is None or (isinstance(val, float) and np.isnan(val)) or isinstance(val, bool):
            raise ValueError(f"Feature '{col}' requires a valid numeric value.")
        try:
            num_val = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{col}' must be numeric; got {val!r}.") from exc

        if num_val < min_val or num_val > max_val:
            raise ValueError(
                f"Feature '{col}' value {num_val} is outside permitted range [{min_val}, {max_val}]."
            )
        if col in ("age", "previous_online_orders_90d", "sessions_last_30_days"):
            cleaned_profile[col] = int(round(num_val))
        else:
            cleaned_profile[col] = float(num_val)

    # 2. Validate attitude rating features (1-5 integer scale)
    r_min, r_max = RATING_RANGE
    for col in ATTITUDE_RATING_FEATURES:
        val = profile[col]
        if val is None or isinstance(val, bool):
            raise ValueError(f"Rating feature '{col}' requires an integer from {r_min} to {r_max}.")
        try:
            f_val = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Rating feature '{col}' must be numeric; got {val!r}.") from exc

        if f_val < r_min or f_val > r_max or (f_val % 1 != 0):
            raise ValueError(
                f"Rating feature '{col}' must be an integer between {r_min} and {r_max}; got {val!r}."
            )
        cleaned_profile[col] = int(f_val)

    # 3. Validate ordinal, nominal, and binary categorical features
    all_cat_maps = {
        **ORDINAL_CATEGORIES_MAP,
        **NOMINAL_CATEGORIES_MAP,
        **BINARY_CATEGORIES_MAP,
    }
    for col, allowed_values in all_cat_maps.items():
        val = profile[col]
        if val not in allowed_values:
            raise ValueError(
                f"Invalid category {val!r} for feature '{col}'. Allowed values: {allowed_values}."
            )
        cleaned_profile[col] = str(val)

    # 4. Cross-field consistency: "No Sale" <=> 0% discount
    sale_type = cleaned_profile["sale_event_type"]
    discount_pct = cleaned_profile["discount_percent_offered"]
    if sale_type == NO_SALE_LABEL and discount_pct > 0:
        raise ValueError(
            "Inconsistent sale context: 'discount_percent_offered' must be 0 when 'sale_event_type' is 'No Sale'."
        )
    if sale_type != NO_SALE_LABEL and discount_pct <= 0:
        raise ValueError(
            f"Inconsistent sale context: 'discount_percent_offered' must be greater than 0 for '{sale_type}'."
        )

    return cleaned_profile


def predict_purchase_intention(
    profile: Dict[str, Any],
    pipeline_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate a single hypothetical customer profile and run inference using the saved pipeline."""
    validated_profile = validate_customer_profile(profile)
    pipeline = load_saved_pipeline(pipeline_path=pipeline_path)

    input_df = pd.DataFrame([validated_profile], columns=ALL_INPUT_FEATURES)
    pred_int = int(pipeline.predict(input_df)[0])
    pred_label = INVERSE_TARGET_MAP.get(pred_int, "Low")

    low_prob: Optional[float] = None
    high_prob: Optional[float] = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        low_prob = round(float(probs[0]), 4)
        high_prob = round(float(probs[1]), 4)
        # Explicit 50% decision threshold: < 50% -> Low (Not Buying), >= 50% -> High (Buying)
        pred_label = "High" if high_prob >= 0.50 else "Low"

    buying_decision = "Buying (>50%)" if pred_label == "High" else "Not Buying (<50%)"

    model_name = "Saved Pipeline"
    if MODEL_METADATA_PATH.exists():
        meta = load_json(MODEL_METADATA_PATH)
        model_name = str(meta.get("selected_model_name", model_name))

    return {
        "predicted_class": pred_label,
        "buying_decision": buying_decision,
        "high_intention_probability": high_prob,
        "low_intention_probability": low_prob,
        "model_used": model_name,
        "disclaimer": (
            "Synthetic-data model estimate: This prediction is generated by a machine learning pipeline "
            "trained on simulated profiles and does not represent empirical consumer behavior."
        ),
    }


def get_sample_customer_profiles() -> Dict[str, Dict[str, Any]]:
    """Return representative hypothetical customer profiles for testing and demonstration."""
    return {
        "High-Engagement Loyal Shopper": {
            "age": 29,
            "region_type": "Metro",
            "preferred_device": "Desktop",
            "preferred_product_category": "Electronics",
            "shopping_frequency": "Weekly",
            "monthly_spending_band": "High (₹12,000-₹35,000)",
            "previous_online_orders_90d": 11,
            "sessions_last_30_days": 22,
            "average_session_duration_seconds": 540.0,
            "pages_viewed_per_session": 14.5,
            "discount_sensitivity": 4,
            "review_influence": 4,
            "payment_trust": 5,
            "delivery_reliability_importance": 4,
            "return_policy_confidence": 5,
            "shipping_cost_sensitivity": 2,
            "website_usability": 5,
            "payment_options_satisfaction": 4,
            "brand_loyalty": 4,
            "cart_abandonment_frequency": "Rarely",
            "promotion_seen_in_session": "Yes",
            "wishlist_usage": "Yes",
            "sale_event_type": "Festival Sale",
            "product_novelty": "New Arrival",
            "discount_percent_offered": 30,
        },
        "Cautious High-Friction Browser": {
            "age": 48,
            "region_type": "Rural",
            "preferred_device": "Mobile",
            "preferred_product_category": "Home & Kitchen",
            "shopping_frequency": "Rarely",
            "monthly_spending_band": "Low (<₹4,000)",
            "previous_online_orders_90d": 1,
            "sessions_last_30_days": 4,
            "average_session_duration_seconds": 110.0,
            "pages_viewed_per_session": 3.2,
            "discount_sensitivity": 4,
            "review_influence": 3,
            "payment_trust": 2,
            "delivery_reliability_importance": 4,
            "return_policy_confidence": 2,
            "shipping_cost_sensitivity": 5,
            "website_usability": 2,
            "payment_options_satisfaction": 2,
            "brand_loyalty": 2,
            "cart_abandonment_frequency": "Often",
            "promotion_seen_in_session": "No",
            "wishlist_usage": "No",
            "sale_event_type": "No Sale",
            "product_novelty": "Regular Item",
            "discount_percent_offered": 0,
        },
        "Undecided Mid-Funnel Shopper": {
            "age": 36,
            "region_type": "Urban",
            "preferred_device": "Mobile",
            "preferred_product_category": "Fashion & Apparel",
            "shopping_frequency": "Monthly",
            "monthly_spending_band": "Moderate (₹4,000-₹12,000)",
            "previous_online_orders_90d": 4,
            "sessions_last_30_days": 10,
            "average_session_duration_seconds": 250.0,
            "pages_viewed_per_session": 6.0,
            "discount_sensitivity": 4,
            "review_influence": 3,
            "payment_trust": 3,
            "delivery_reliability_importance": 4,
            "return_policy_confidence": 2,
            "shipping_cost_sensitivity": 4,
            "website_usability": 3,
            "payment_options_satisfaction": 3,
            "brand_loyalty": 3,
            "cart_abandonment_frequency": "Sometimes",
            "promotion_seen_in_session": "No",
            "wishlist_usage": "No",
            "sale_event_type": "Regular Discount",
            "product_novelty": "Regular Item",
            "discount_percent_offered": 10,
        },
    }


if __name__ == "__main__":
    samples = get_sample_customer_profiles()
    for label, prof in samples.items():
        res = predict_purchase_intention(prof)
        print(f"[{label}] -> Predicted: {res['predicted_class']} (P(High)={res['high_intention_probability']}, P(Low)={res['low_intention_probability']})")

