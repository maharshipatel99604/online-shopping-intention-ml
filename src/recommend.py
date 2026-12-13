"""Explanation and what-if action recommendations built on top of the saved pipeline.

IMPORTANT (synthetic data): every number produced here comes from *querying the fitted model*
with modified hypothetical profiles. The results describe associations learned from the simulated
dataset, NOT proven causal effects on real customers. They are "simulated what-if" estimates.

Two analyses are provided:

1. `explain_prediction` - one-at-a-time ablation. Each feature of the profile is replaced by the
   typical (training-set median / mode) value and the change in P(High) is recorded. A negative
   impact means the feature currently pulls the probability DOWN relative to a typical shopper.
   This is model-agnostic (works for Logistic Regression, trees, forests) but ignores interactions
   between several features changed at once.
2. `recommend_actions` - each platform "lever" (e.g. clearer return policy) is expressed as an
   assumed change to a profile feature, the saved model is re-queried, and levers are ranked by
   the resulting probability gain. A greedy combined plan applies the best lever, re-evaluates
   the rest on the updated profile, and repeats.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data_processing import deduplicate_and_validate_base_records, split_train_test_data
from src.data_validation import load_dataset
from src.predict import load_saved_pipeline, validate_customer_profile
from src.utils import (
    ALL_INPUT_FEATURES,
    ATTITUDE_RATING_FEATURES,
    BINARY_CATEGORIES_MAP,
    NO_SALE_LABEL,
    NOMINAL_CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    ORDINAL_CATEGORIES_MAP,
)

# Decision threshold: < 50% = Not Buying (Low), >= 50% = Buying (High)
DECISION_THRESHOLD: float = 0.50
# Ignore effects smaller than this many percentage points (noise level)
MIN_EFFECT_PP: float = 0.5
# Ignore explanation factors whose log-odds effect is smaller than this (noise level)
MIN_LOGODDS_EFFECT: float = 0.05

FEATURE_LABELS: Dict[str, str] = {
    "age": "Age",
    "region_type": "Region type",
    "preferred_device": "Preferred device",
    "preferred_product_category": "Preferred product category",
    "shopping_frequency": "Shopping frequency",
    "monthly_spending_band": "Monthly spending band",
    "previous_online_orders_90d": "Orders in last 90 days",
    "sessions_last_30_days": "Browsing sessions (30 days)",
    "average_session_duration_seconds": "Average session duration",
    "pages_viewed_per_session": "Pages viewed per session",
    "discount_sensitivity": "Discount sensitivity",
    "review_influence": "Review influence",
    "payment_trust": "Payment trust",
    "delivery_reliability_importance": "Delivery reliability importance",
    "return_policy_confidence": "Return policy confidence",
    "shipping_cost_sensitivity": "Shipping cost sensitivity",
    "website_usability": "Website usability",
    "payment_options_satisfaction": "Payment options satisfaction",
    "brand_loyalty": "Brand loyalty",
    "cart_abandonment_frequency": "Cart abandonment frequency",
    "promotion_seen_in_session": "Promotion seen in session",
    "wishlist_usage": "Wishlist usage",
    "sale_event_type": "Sale event & discount offered",
    "discount_percent_offered": "Discount offered (%)",
    "product_novelty": "Product novelty",
}


def probability_band(prob_high: float) -> str:
    """Convert P(High) into Not Buying (<50%) vs Buying (>50%) using the 50% cutoff."""
    if prob_high >= DECISION_THRESHOLD:
        return "Buying (>50%)"
    return "Not Buying (<50%)"



@lru_cache(maxsize=1)
def get_reference_profile() -> Dict[str, Any]:
    """Typical shopper: training-set median (numeric/ratings) and mode (categorical/binary).

    Computed from the same stratified training split used for model development, so the
    reference does not use test-set information. Sale event type and discount percentage are
    kept mutually consistent so the reference profile is itself a valid profile.
    """
    raw_df = load_dataset()
    dedup_df = deduplicate_and_validate_base_records(raw_df)
    X_train, _, _, _ = split_train_test_data(dedup_df)

    reference: Dict[str, Any] = {}
    int_numeric = {"age", "previous_online_orders_90d", "sessions_last_30_days"}
    for col in NUMERICAL_FEATURES:
        median_val = float(X_train[col].median())
        reference[col] = int(round(median_val)) if col in int_numeric else round(median_val, 1)
    for col in ATTITUDE_RATING_FEATURES:
        reference[col] = int(round(float(X_train[col].median())))
    for col in list(ORDINAL_CATEGORIES_MAP) + NOMINAL_CATEGORICAL_FEATURES + list(BINARY_CATEGORIES_MAP):
        reference[col] = str(X_train[col].mode(dropna=True).iloc[0])

    # For the coupled sale condition, use a moderate "Regular Discount" at its training-set
    # median discount (~15%) as the reference baseline, so that "No Sale (0% off)" is surfaced
    # as pulling probability down and "Flash/Festival Sale" is surfaced as pushing it up.
    reference["sale_event_type"] = "Regular Discount"
    reg_disc = X_train.loc[
        X_train["sale_event_type"] == "Regular Discount",
        "discount_percent_offered",
    ]
    reference["discount_percent_offered"] = round(max(1.0, float(reg_disc.median())), 1)
    return reference


def _probs_high(pipeline: Any, profiles: List[Dict[str, Any]]) -> np.ndarray:
    """Vectorised P(High) for a list of validated profiles using the saved pipeline."""
    frame = pd.DataFrame(profiles, columns=ALL_INPUT_FEATURES)
    return pipeline.predict_proba(frame)[:, 1]


# ----------------------------------------------------------------------------------------------
# 1. WHY is the probability high / low?
# ----------------------------------------------------------------------------------------------
def explain_prediction(
    profile: Dict[str, Any],
    pipeline_path: Optional[Path] = None,
    top_n: int = 5,
) -> Dict[str, Any]:
    """Explain a prediction by comparing the profile with a typical shopper, one feature at a time.

    Because `sale_event_type` and `discount_percent_offered` are coupled by a domain rule
    (0% iff No Sale), they are ablated together as a single factor so every ablated variant
    remains a valid customer profile.
    """
    validated = validate_customer_profile(profile)
    pipeline = load_saved_pipeline(pipeline_path=pipeline_path)
    reference = get_reference_profile()

    variants: List[Dict[str, Any]] = [validated]
    ablation_meta: List[Dict[str, Any]] = []
    for feature in ALL_INPUT_FEATURES:
        if feature == "discount_percent_offered":
            # Ablated jointly with sale_event_type to preserve domain validity
            continue
        if feature == "sale_event_type":
            if (
                validated["sale_event_type"] == reference["sale_event_type"]
                and validated["discount_percent_offered"] == reference["discount_percent_offered"]
            ):
                continue
            variant = dict(validated)
            variant["sale_event_type"] = reference["sale_event_type"]
            variant["discount_percent_offered"] = reference["discount_percent_offered"]
            variants.append(variant)
            ablation_meta.append(
                {
                    "feature": "sale_event_type",
                    "label": FEATURE_LABELS["sale_event_type"],
                    "your_value": (
                        f"{validated['sale_event_type']} "
                        f"({validated['discount_percent_offered']:g}% off)"
                    ),
                    "typical_value": (
                        f"{reference['sale_event_type']} "
                        f"({reference['discount_percent_offered']:g}% off)"
                    ),
                }
            )
            continue

        if validated[feature] == reference[feature]:
            continue
        variant = dict(validated)
        variant[feature] = reference[feature]
        variants.append(variant)
        ablation_meta.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "your_value": validated[feature],
                "typical_value": reference[feature],
            }
        )

    probs = _probs_high(pipeline, variants)
    base_prob = float(probs[0])

    def _logit(p: float) -> float:
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        return float(np.log(p / (1.0 - p)))

    factors: List[Dict[str, Any]] = []
    for idx, meta in enumerate(ablation_meta, start=1):
        # impact > 0: this feature value raises P(High) versus the typical value.
        # Log-odds impact is used for ranking because percentage-point changes shrink when the
        # probability is already very close to 0% or 100% (sigmoid saturation).
        impact_logodds = _logit(base_prob) - _logit(float(probs[idx]))
        impact_pp = (base_prob - float(probs[idx])) * 100.0
        factors.append(
            {
                **meta,
                "impact_logodds": round(impact_logodds, 3),
                "impact_pp": round(impact_pp, 2),
            }
        )

    helps = sorted(
        [f for f in factors if f["impact_logodds"] >= MIN_LOGODDS_EFFECT],
        key=lambda f: f["impact_logodds"],
        reverse=True,
    )
    hurts = sorted(
        [f for f in factors if f["impact_logodds"] <= -MIN_LOGODDS_EFFECT],
        key=lambda f: f["impact_logodds"],
    )
    return {
        "probability_high": round(base_prob, 4),
        "probability_high_percent": round(base_prob * 100.0, 1),
        "band": probability_band(base_prob),
        "holding_probability_down": hurts[:top_n],
        "pushing_probability_up": helps[:top_n],
        "all_factors": sorted(factors, key=lambda f: f["impact_logodds"]),
        "method_note": (
            "One-at-a-time comparison with a typical shopper (training median/mode), ranked by "
            "log-odds change. Simulated associations from synthetic data, not causal effects."
        ),
    }


# ----------------------------------------------------------------------------------------------
# 2. What is the BEST ACTION to increase the probability?
# ----------------------------------------------------------------------------------------------
def _rating_shift(feature: str, delta: int) -> Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]:
    def apply(profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        new_val = int(min(5, max(1, profile[feature] + delta)))
        if new_val == profile[feature]:
            return None  # already at the scale limit - lever cannot help further
        updated = dict(profile)
        updated[feature] = new_val
        return updated

    return apply


def _set_value(feature: str, value: str) -> Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]:
    def apply(profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if profile[feature] == value:
            return None
        updated = dict(profile)
        updated[feature] = value
        return updated

    return apply


def _abandonment_down(levels: int) -> Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]:
    order = ORDINAL_CATEGORIES_MAP["cart_abandonment_frequency"]

    def apply(profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        idx = order.index(profile["cart_abandonment_frequency"])
        new_idx = max(0, idx - levels)
        if new_idx == idx:
            return None
        updated = dict(profile)
        updated["cart_abandonment_frequency"] = order[new_idx]
        return updated

    return apply


def _start_regular_discount(profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """No active sale -> Regular Discount of 15% (sale type and discount change together)."""
    if profile["sale_event_type"] != NO_SALE_LABEL:
        return None
    updated = dict(profile)
    updated["sale_event_type"] = "Regular Discount"
    updated["discount_percent_offered"] = 15.0
    return updated


def _run_flash_sale(profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Flash Sale with discount between 30% and 50% (the range seen for flash sales in the data)."""
    new_discount = float(min(50.0, max(30.0, profile["discount_percent_offered"])))
    if profile["sale_event_type"] == "Flash Sale" and new_discount == profile["discount_percent_offered"]:
        return None
    updated = dict(profile)
    updated["sale_event_type"] = "Flash Sale"
    updated["discount_percent_offered"] = new_discount
    return updated


def _deepen_discount(profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """+10 percentage points, only when a sale is already active (keeps the pair valid)."""
    if profile["sale_event_type"] == NO_SALE_LABEL:
        return None
    new_discount = float(min(70.0, profile["discount_percent_offered"] + 10.0))
    if new_discount == profile["discount_percent_offered"]:
        return None
    updated = dict(profile)
    updated["discount_percent_offered"] = new_discount
    return updated


# Each lever = a platform action expressed as an ASSUMED change to a profile feature.
# The effect sizes are assumptions of this what-if tool (documented in docs/methodology.md).
ACTION_LEVERS: List[Dict[str, Any]] = [
    {
        "id": "show_promotion",
        "title": "Show a targeted promotion in the session",
        "assumed_change": "promotion_seen_in_session: No -> Yes",
        "apply": _set_value("promotion_seen_in_session", "Yes"),
    },
    {
        "id": "wishlist_nudge",
        "title": "Encourage wishlist use (save-for-later prompts)",
        "assumed_change": "wishlist_usage: No -> Yes",
        "apply": _set_value("wishlist_usage", "Yes"),
    },
    {
        "id": "free_shipping",
        "title": "Offer free / cheaper shipping (e.g. above a basket value)",
        "assumed_change": "shipping_cost_sensitivity: -2 levels (min 1)",
        "apply": _rating_shift("shipping_cost_sensitivity", -2),
    },
    {
        "id": "easy_returns",
        "title": "Show a clear, easy return policy at product and checkout pages",
        "assumed_change": "return_policy_confidence: +2 levels (max 5)",
        "apply": _rating_shift("return_policy_confidence", 2),
    },
    {
        "id": "trust_badges",
        "title": "Add secure-payment trust badges and buyer protection messaging",
        "assumed_change": "payment_trust: +2 levels (max 5)",
        "apply": _rating_shift("payment_trust", 2),
    },
    {
        "id": "simplify_checkout",
        "title": "Simplify navigation and checkout flow",
        "assumed_change": "website_usability: +2 levels (max 5)",
        "apply": _rating_shift("website_usability", 2),
    },
    {
        "id": "more_payment_options",
        "title": "Add preferred payment options (UPI, wallets, COD, EMI)",
        "assumed_change": "payment_options_satisfaction: +2 levels (max 5)",
        "apply": _rating_shift("payment_options_satisfaction", 2),
    },
    {
        "id": "cart_recovery",
        "title": "Cart-recovery reminders and checkout assistance",
        "assumed_change": "cart_abandonment_frequency: one level less often",
        "apply": _abandonment_down(1),
    },
    {
        "id": "start_discount",
        "title": "Run a regular discount on the product (when no sale is active)",
        "assumed_change": "sale_event_type: No Sale -> Regular Discount (15% off)",
        "apply": _start_regular_discount,
    },
    {
        "id": "flash_sale",
        "title": "Run a time-limited flash sale (urgency + at least 30% off)",
        "assumed_change": "sale_event_type -> Flash Sale, discount_percent_offered at least 30%",
        "apply": _run_flash_sale,
    },
    {
        "id": "deeper_discount",
        "title": "Increase the current discount by 10 percentage points",
        "assumed_change": "discount_percent_offered: +10 points (max 70%), sale already active",
        "apply": _deepen_discount,
    },
    {
        "id": "feature_new_arrival",
        "title": "Promote a New Arrival instead of a regular / clearance item",
        "assumed_change": "product_novelty: -> New Arrival",
        "apply": _set_value("product_novelty", "New Arrival"),
    },
]


def _evaluate_levers(
    pipeline: Any, current_profile: Dict[str, Any], levers: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Apply each lever to `current_profile`, query the model once, and return gains."""
    candidates: List[Dict[str, Any]] = []
    variants: List[Dict[str, Any]] = []
    for lever in levers:
        updated = lever["apply"](current_profile)
        if updated is not None:
            candidates.append(lever)
            variants.append(updated)
    if not variants:
        return []

    base_prob = float(_probs_high(pipeline, [current_profile])[0])
    new_probs = _probs_high(pipeline, variants)
    results = []
    for lever, updated, new_prob in zip(candidates, variants, new_probs):
        results.append(
            {
                "id": lever["id"],
                "title": lever["title"],
                "assumed_change": lever["assumed_change"],
                "gain_pp": round((float(new_prob) - base_prob) * 100.0, 2),
                "new_probability_percent": round(float(new_prob) * 100.0, 1),
                "_updated_profile": updated,
            }
        )
    return results


def recommend_actions(
    profile: Dict[str, Any],
    pipeline_path: Optional[Path] = None,
    max_plan_steps: int = 3,
) -> Dict[str, Any]:
    """Rank single actions by probability gain and build a greedy combined action plan."""
    validated = validate_customer_profile(profile)
    pipeline = load_saved_pipeline(pipeline_path=pipeline_path)

    base_prob = float(_probs_high(pipeline, [validated])[0])

    single = _evaluate_levers(pipeline, validated, ACTION_LEVERS)
    ranked = sorted(single, key=lambda r: r["gain_pp"], reverse=True)
    ranked_public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in ranked]

    # Greedy plan: apply the best lever, then re-evaluate the remaining levers on the new profile
    plan: List[Dict[str, Any]] = []
    current = validated
    remaining = list(ACTION_LEVERS)
    for _ in range(max_plan_steps):
        step_results = _evaluate_levers(pipeline, current, remaining)
        step_results = [r for r in step_results if r["gain_pp"] > MIN_EFFECT_PP / 5.0]
        if not step_results:
            break
        best = max(step_results, key=lambda r: r["gain_pp"])
        plan.append(
            {
                "step": len(plan) + 1,
                "id": best["id"],
                "title": best["title"],
                "assumed_change": best["assumed_change"],
                "step_gain_pp": best["gain_pp"],
                "probability_after_step_percent": best["new_probability_percent"],
            }
        )
        current = best["_updated_profile"]
        remaining = [lever for lever in remaining if lever["id"] != best["id"]]

    projected_prob = float(_probs_high(pipeline, [current])[0])
    return {
        "baseline_probability_percent": round(base_prob * 100.0, 1),
        "ranked_actions": ranked_public,
        "combined_plan": plan,
        "projected_probability_percent": round(projected_prob * 100.0, 1),
        "total_gain_pp": round((projected_prob - base_prob) * 100.0, 2),
        "already_near_maximum": len(plan) == 0,
        "method_note": (
            "Simulated what-if: each action is an assumed change to a profile feature and the saved "
            "model is re-queried. Gains are model associations on synthetic data, not guaranteed "
            "real-world effects."
        ),
    }


# ----------------------------------------------------------------------------------------------
# 3. 5-Pillar Shopping Intention Breakdown (0-10 Scale) & Behavioural Persona Classification
# ----------------------------------------------------------------------------------------------
def _pillar_level(score: float) -> str:
    if score >= 6.7:
        return "Strong"
    if score >= 4.0:
        return "Moderate"
    return "Weak"


def _raw_pillar_scores(validated: Dict[str, Any]) -> Dict[str, float]:
    """Compute 0-10 scores across the 5 behavioral intention pillars (higher = stronger intent)."""
    # 1. Browsing Engagement (pages viewed, session duration, 30-day session count)
    pages_norm = min(1.0, max(0.0, (float(validated["pages_viewed_per_session"]) - 1.0) / 17.0))
    dur_norm = min(
        1.0, max(0.0, (float(validated["average_session_duration_seconds"]) - 20.0) / 580.0)
    )
    sess_norm = min(1.0, max(0.0, (float(validated["sessions_last_30_days"]) - 1.0) / 29.0))
    engagement = 10.0 * (0.45 * pages_norm + 0.30 * dur_norm + 0.25 * sess_norm)

    # 2. Platform Trust & UX (payment trust, return policy confidence, usability, payment options)
    mean_trust = (
        float(validated["payment_trust"])
        + float(validated["return_policy_confidence"])
        + float(validated["website_usability"])
        + float(validated["payment_options_satisfaction"])
    ) / 4.0
    trust_ux = 10.0 * (mean_trust - 1.0) / 4.0

    # 3. Offer & Deal Appeal (active sale event, discount %, promo banner, novelty, price sensitivity)
    disc_pct = float(validated["discount_percent_offered"])
    disc_sens = int(validated["discount_sensitivity"])
    disc_norm = min(1.0, max(0.0, disc_pct / 45.0))
    sale_bonus_map = {
        NO_SALE_LABEL: 0.0,
        "Regular Discount": 0.35,
        "Festival Sale": 0.80,
        "Flash Sale": 0.90,
    }
    sale_bonus = sale_bonus_map.get(str(validated["sale_event_type"]), 0.0)
    promo_norm = 1.0 if validated["promotion_seen_in_session"] == "Yes" else 0.0
    novelty_val = str(validated["product_novelty"])
    if novelty_val == "New Arrival":
        novelty_norm = 0.85
    elif novelty_val == "Clearance Item":
        novelty_norm = 0.85 if disc_sens >= 4 else 0.60
    else:
        novelty_norm = 0.35

    raw_appeal = 0.45 * disc_norm + 0.25 * sale_bonus + 0.20 * promo_norm + 0.10 * novelty_norm
    if disc_pct <= 0.0 and disc_sens >= 4:
        raw_appeal *= 0.60
    elif disc_pct >= 20.0 and disc_sens >= 4:
        raw_appeal = min(1.0, raw_appeal * 1.12)
    deal_appeal = 10.0 * min(1.0, max(0.0, raw_appeal))

    # 4. Checkout Readiness (low cart abandonment, low shipping-fee friction, strong return confidence)
    abandon_order = ORDINAL_CATEGORIES_MAP["cart_abandonment_frequency"]
    abandon_idx = abandon_order.index(validated["cart_abandonment_frequency"])
    abandon_smooth = 1.0 - (abandon_idx / max(1, len(abandon_order) - 1))
    shipping_smooth = 1.0 - ((float(validated["shipping_cost_sensitivity"]) - 1.0) / 4.0)
    return_smooth = (float(validated["return_policy_confidence"]) - 1.0) / 4.0
    checkout_readiness = 10.0 * (
        0.50 * abandon_smooth + 0.30 * shipping_smooth + 0.20 * return_smooth
    )

    # 5. Habit & Loyalty (shopping frequency, monthly spending in INR, 90d orders, brand loyalty, wishlist)
    freq_order = ORDINAL_CATEGORIES_MAP["shopping_frequency"]
    spend_order = ORDINAL_CATEGORIES_MAP["monthly_spending_band"]
    freq_norm = freq_order.index(validated["shopping_frequency"]) / max(1, len(freq_order) - 1)
    spend_norm = spend_order.index(validated["monthly_spending_band"]) / max(1, len(spend_order) - 1)
    orders_norm = min(1.0, max(0.0, float(validated["previous_online_orders_90d"]) / 14.0))
    loyalty_norm = (float(validated["brand_loyalty"]) - 1.0) / 4.0
    wish_norm = 1.0 if validated["wishlist_usage"] == "Yes" else 0.0
    habit_loyalty = 10.0 * (
        0.30 * freq_norm
        + 0.20 * spend_norm
        + 0.25 * orders_norm
        + 0.15 * loyalty_norm
        + 0.10 * wish_norm
    )

    return {
        "engagement": round(engagement, 1),
        "trust_ux": round(trust_ux, 1),
        "deal_appeal": round(deal_appeal, 1),
        "checkout_readiness": round(checkout_readiness, 1),
        "habit_loyalty": round(habit_loyalty, 1),
    }


def compute_intention_pillars(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a 5-pillar behavioral intention breakdown (0-10) compared against a typical shopper."""
    validated = validate_customer_profile(profile)
    reference = get_reference_profile()

    user_scores = _raw_pillar_scores(validated)
    ref_scores = _raw_pillar_scores(reference)

    pillar_specs = [
        (
            "engagement",
            "Browsing Engagement",
            "Pages/session, session duration & 30-day visits",
        ),
        (
            "trust_ux",
            "Platform Trust & UX",
            "Payment trust, return confidence, usability & payment options",
        ),
        (
            "deal_appeal",
            "Offer & Deal Appeal",
            "Active sale event, discount %, promo banner & product novelty",
        ),
        (
            "checkout_readiness",
            "Checkout Readiness",
            "Low cart abandonment, low shipping-fee friction & return assurance",
        ),
        (
            "habit_loyalty",
            "Habit & Loyalty",
            "Shopping frequency, monthly spend (₹), past orders & brand loyalty",
        ),
    ]

    pillars: List[Dict[str, Any]] = []
    for key, title, summary in pillar_specs:
        sc = user_scores[key]
        typ = ref_scores[key]
        pillars.append(
            {
                "id": key,
                "pillar": title,
                "score": sc,
                "typical_score": typ,
                "delta_vs_typical": round(sc - typ, 1),
                "level": _pillar_level(sc),
                "what_it_measures": summary,
            }
        )

    strongest = max(pillars, key=lambda p: p["score"])
    weakest = min(pillars, key=lambda p: p["score"])
    friction_risk = round(10.0 - user_scores["checkout_readiness"], 1)

    return {
        "pillars": pillars,
        "scores_by_id": user_scores,
        "typical_scores_by_id": ref_scores,
        "overall_pillar_average": round(float(np.mean(list(user_scores.values()))), 1),
        "checkout_friction_risk": friction_risk,
        "strongest_pillar": strongest,
        "weakest_pillar": weakest,
    }


def classify_shopper_persona(
    profile: Dict[str, Any],
    pillar_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assign an interpretable behavioral shopper persona from the profile and its 5-pillar scores."""
    validated = validate_customer_profile(profile)
    report = pillar_report if pillar_report is not None else compute_intention_pillars(validated)
    sc = report["scores_by_id"]

    disc_sens = int(validated["discount_sensitivity"])
    ship_sens = int(validated["shipping_cost_sensitivity"])
    abandon = str(validated["cart_abandonment_frequency"])
    sale_type = str(validated["sale_event_type"])

    if sc["habit_loyalty"] >= 6.5 and sc["trust_ux"] >= 6.5 and sc["checkout_readiness"] >= 5.5:
        persona = "Loyal Power Buyer"
        description = (
            "Frequent, high-trust shopper with strong repeat-order habits and smooth checkout completion."
        )
    elif disc_sens >= 4 and (sc["deal_appeal"] >= 5.5 or sale_type in ("Flash Sale", "Festival Sale")):
        persona = "Deal-Driven Bargain Hunter"
        description = (
            "Price-conscious shopper whose purchase intention is strongly activated by active sales and discounts."
        )
    elif sc["engagement"] >= 5.0 and (sc["trust_ux"] < 5.0 or sc["checkout_readiness"] < 4.5):
        persona = "Hesitant Window Shopper"
        description = (
            "Browses deeply across pages and sessions, but hesitates at checkout due to trust or friction barriers."
        )
    elif sc["checkout_readiness"] < 4.2 and (ship_sens >= 4 or abandon in ("Often", "Always")):
        persona = "Friction-Blocked Cart Abandoner"
        description = (
            "Sensitive to delivery costs and return risk, leading to frequent cart abandonment before payment."
        )
    elif sc["trust_ux"] < 4.2:
        persona = "Trust-Cautious Skeptic"
        description = (
            "Holds back primarily due to low confidence in payment security, return policies, or site usability."
        )
    elif disc_sens >= 4 and sc["deal_appeal"] < 3.5:
        persona = "Deal-Waiting Price Seeker"
        description = (
            "Discount-sensitive shopper browsing without a compelling active promotion or price markdown."
        )
    elif sc["engagement"] < 3.0 and sc["habit_loyalty"] < 3.5:
        persona = "Casual Low-Intent Visitor"
        description = (
            "Light browser with infrequent shopping habits, short session activity, and low immediate urgency."
        )
    else:
        persona = "Balanced Mid-Funnel Explorer"
        description = (
            "Moderate engagement and platform trust; responsive to targeted offers and checkout reassurance."
        )

    return {
        "persona": persona,
        "description": description,
        "strongest_pillar": f"{report['strongest_pillar']['pillar']} ({report['strongest_pillar']['score']:.1f}/10)",
        "primary_bottleneck": f"{report['weakest_pillar']['pillar']} ({report['weakest_pillar']['score']:.1f}/10)",
        "checkout_friction_risk": report["checkout_friction_risk"],
    }


if __name__ == "__main__":
    from src.predict import get_sample_customer_profiles

    for name, prof in get_sample_customer_profiles().items():
        exp = explain_prediction(prof)
        rec = recommend_actions(prof)
        pil = compute_intention_pillars(prof)
        per = classify_shopper_persona(prof, pil)
        print(f"\n=== {name}: P(High) = {exp['probability_high_percent']}% [{exp['band']}] ===")
        print(f"Persona: {per['persona']} — {per['description']}")
        print("Pillars:", [(p["pillar"], p["score"]) for p in pil["pillars"]])
        print("Holding it down:", [(f['label'], f['impact_pp']) for f in exp["holding_probability_down"]])
        print("Pushing it up:  ", [(f['label'], f['impact_pp']) for f in exp["pushing_probability_up"]])
        print("Plan:", [(s['title'], s['probability_after_step_percent']) for s in rec["combined_plan"]])
