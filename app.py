"""Deployable Streamlit Web Application for Online Shopping Intention & Customer Behaviour Analysis."""

from __future__ import annotations

from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_processing import (
    build_preprocessor,
    deduplicate_and_validate_base_records,
    split_train_test_data,
)
from src.data_validation import load_dataset
from src.generate_synthetic_data import generate_and_save_raw_dataset
from src.predict import (
    get_sample_customer_profiles,
    predict_purchase_intention,
)
from src.recommend import (
    classify_shopper_persona,
    compute_intention_pillars,
    explain_prediction,
    recommend_actions,
)
from src.utils import (
    BINARY_CATEGORIES_MAP,
    FINAL_PIPELINE_PATH,
    NOMINAL_CATEGORIES_MAP,
    ORDINAL_CATEGORIES_MAP,
    RANDOM_SEED,
    RAW_DATA_PATH,
    ensure_directories,
)

st.set_page_config(
    page_title="Online Shopping Intention & Behaviour Analyzer",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource(show_spinner="Initializing intention analysis model...")
def ensure_deployment_artifacts() -> bool:
    """Ensure dataset and trained pipeline exist so cloud deployments work out-of-the-box."""
    ensure_directories()
    if not RAW_DATA_PATH.exists():
        generate_and_save_raw_dataset(RAW_DATA_PATH)

    if not FINAL_PIPELINE_PATH.exists():
        raw_df = load_dataset(RAW_DATA_PATH)
        dedup_df = deduplicate_and_validate_base_records(raw_df)
        X_train, _, y_train, _ = split_train_test_data(dedup_df)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(include_engineered=True, scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        class_weight=None,
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        FINAL_PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, FINAL_PIPELINE_PATH)
    return True


def _build_pillar_bar_figure(pillars: List[Dict[str, Any]]) -> plt.Figure:
    """Create a dark-themed grouped bar graph comparing this shopper vs. a typical shopper (0-10)."""
    labels = [str(p["pillar"]) for p in pillars]
    user_vals = [float(p["score"]) for p in pillars]
    typ_vals = [float(p["typical_score"]) for p in pillars]

    x = np.arange(len(labels))
    bar_width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 3.9), dpi=130)
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#1E2530")

    ax.grid(axis="y", color="#334155", linestyle="--", linewidth=0.8, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)

    bars_user = ax.bar(
        x - bar_width / 2,
        user_vals,
        width=bar_width,
        color="#3B82F6",
        edgecolor="#60A5FA",
        linewidth=0.8,
        label="This Shopper",
        zorder=3,
    )
    bars_typ = ax.bar(
        x + bar_width / 2,
        typ_vals,
        width=bar_width,
        color="#64748B",
        edgecolor="#94A3B8",
        linewidth=0.8,
        label="Typical Shopper",
        zorder=3,
    )

    for bar in bars_user:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.2,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            color="#FAFAFA",
            fontsize=9.5,
        )

    for bar in bars_typ:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.2,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            color="#CBD5E1",
            fontsize=9.0,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#FAFAFA", fontsize=10)
    ax.set_ylim(0, 11.3)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_yticklabels(["0", "2", "4", "6", "8", "10"], color="#CBD5E1", fontsize=9)
    ax.set_ylabel("Intention Score (0–10)", color="#FAFAFA", fontsize=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#FAFAFA")

    legend = ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#0E1117",
        edgecolor="#334155",
        fontsize=9.5,
    )
    for text in legend.get_texts():
        text.set_color("#FAFAFA")

    fig.tight_layout()
    return fig


def render_intention_analyzer() -> None:
    ensure_deployment_artifacts()

    st.title("🛒 Online Shopping Intention & Customer Behaviour Analyzer")
    st.caption(
        "Analyze a shopper's 5-pillar behavioural profile, shopper persona, purchase intention score "
        "(<50% Low Intention vs. >50% High Intention), key intention drivers, and best conversion actions."
    )

    samples = get_sample_customer_profiles()
    preset_options = list(samples.keys())
    preset_choice = st.selectbox(
        "Quick-load a sample customer profile:",
        options=preset_options,
        index=1,
    )
    defaults = samples[preset_choice]

    with st.form("prediction_form"):
        st.subheader("1. Customer Profile")
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age", min_value=18, max_value=75, value=int(defaults["age"]), step=1)
        region_type = c2.selectbox(
            "Region",
            options=NOMINAL_CATEGORIES_MAP["region_type"],
            index=NOMINAL_CATEGORIES_MAP["region_type"].index(defaults["region_type"]),
        )
        preferred_device = c3.selectbox(
            "Device",
            options=NOMINAL_CATEGORIES_MAP["preferred_device"],
            index=NOMINAL_CATEGORIES_MAP["preferred_device"].index(defaults["preferred_device"]),
        )
        preferred_product_category = c4.selectbox(
            "Product Category",
            options=NOMINAL_CATEGORIES_MAP["preferred_product_category"],
            index=NOMINAL_CATEGORIES_MAP["preferred_product_category"].index(
                defaults["preferred_product_category"]
            ),
        )

        st.subheader("2. Shopping & Browsing Activity")
        h1, h2, h3, h4 = st.columns(4)
        shopping_frequency = h1.selectbox(
            "Shopping Frequency",
            options=ORDINAL_CATEGORIES_MAP["shopping_frequency"],
            index=ORDINAL_CATEGORIES_MAP["shopping_frequency"].index(defaults["shopping_frequency"]),
        )
        monthly_spending_band = h2.selectbox(
            "Monthly Spending",
            options=ORDINAL_CATEGORIES_MAP["monthly_spending_band"],
            index=ORDINAL_CATEGORIES_MAP["monthly_spending_band"].index(defaults["monthly_spending_band"]),
        )
        cart_abandonment_frequency = h3.selectbox(
            "Cart Abandonment",
            options=ORDINAL_CATEGORIES_MAP["cart_abandonment_frequency"],
            index=ORDINAL_CATEGORIES_MAP["cart_abandonment_frequency"].index(
                defaults["cart_abandonment_frequency"]
            ),
        )
        wishlist_usage = h4.selectbox(
            "Uses Wishlist",
            options=BINARY_CATEGORIES_MAP["wishlist_usage"],
            index=BINARY_CATEGORIES_MAP["wishlist_usage"].index(defaults["wishlist_usage"]),
        )

        h5, h6, h7, h8 = st.columns(4)
        previous_online_orders_90d = h5.number_input(
            "Orders (Last 90 Days)",
            min_value=0,
            max_value=60,
            value=int(defaults["previous_online_orders_90d"]),
            step=1,
        )
        sessions_last_30_days = h6.number_input(
            "Sessions (Last 30 Days)",
            min_value=1,
            max_value=120,
            value=int(defaults["sessions_last_30_days"]),
            step=1,
        )
        pages_viewed_per_session = h7.number_input(
            "Pages Viewed / Session",
            min_value=1.0,
            max_value=50.0,
            value=float(defaults["pages_viewed_per_session"]),
            step=0.5,
        )
        average_session_duration_seconds = h8.number_input(
            "Session Duration (Seconds)",
            min_value=20.0,
            max_value=2400.0,
            value=float(defaults["average_session_duration_seconds"]),
            step=10.0,
        )

        st.subheader("3. Offer & Product Condition")
        s1, s2, s3, s4 = st.columns(4)
        sale_event_type = s1.selectbox(
            "Active Sale Event",
            options=NOMINAL_CATEGORIES_MAP["sale_event_type"],
            index=NOMINAL_CATEGORIES_MAP["sale_event_type"].index(defaults["sale_event_type"]),
        )
        discount_percent_offered = s2.number_input(
            "Discount Offered (%) [0 if No Sale]",
            min_value=0.0,
            max_value=70.0,
            value=float(defaults["discount_percent_offered"]),
            step=1.0,
        )
        promotion_seen_in_session = s3.selectbox(
            "Saw Promotion Banner",
            options=BINARY_CATEGORIES_MAP["promotion_seen_in_session"],
            index=BINARY_CATEGORIES_MAP["promotion_seen_in_session"].index(
                defaults["promotion_seen_in_session"]
            ),
        )
        product_novelty = s4.selectbox(
            "Product Type",
            options=NOMINAL_CATEGORIES_MAP["product_novelty"],
            index=NOMINAL_CATEGORIES_MAP["product_novelty"].index(defaults["product_novelty"]),
        )

        st.subheader("4. Customer Attitudes (1 = Low, 5 = High)")
        a1, a2, a3 = st.columns(3)
        payment_trust = a1.slider("Payment Trust", 1, 5, int(defaults["payment_trust"]))
        return_policy_confidence = a2.slider(
            "Return Policy Confidence", 1, 5, int(defaults["return_policy_confidence"])
        )
        website_usability = a3.slider("Website Usability", 1, 5, int(defaults["website_usability"]))

        a4, a5, a6 = st.columns(3)
        discount_sensitivity = a4.slider(
            "Discount Sensitivity", 1, 5, int(defaults["discount_sensitivity"])
        )
        shipping_cost_sensitivity = a5.slider(
            "Shipping Cost Sensitivity", 1, 5, int(defaults["shipping_cost_sensitivity"])
        )
        review_influence = a6.slider("Review Influence", 1, 5, int(defaults["review_influence"]))

        a7, a8, a9 = st.columns(3)
        delivery_reliability_importance = a7.slider(
            "Delivery Reliability Importance", 1, 5, int(defaults["delivery_reliability_importance"])
        )
        payment_options_satisfaction = a8.slider(
            "Payment Options Satisfaction", 1, 5, int(defaults["payment_options_satisfaction"])
        )
        brand_loyalty = a9.slider("Brand Loyalty", 1, 5, int(defaults["brand_loyalty"]))

        submitted = st.form_submit_button("Analyze Shopping Intention", type="primary")

    if submitted:
        effective_discount = (
            0.0
            if sale_event_type == "No Sale"
            else (discount_percent_offered if discount_percent_offered > 0 else 10.0)
        )
        input_profile: Dict[str, Any] = {
            "age": age,
            "region_type": region_type,
            "preferred_device": preferred_device,
            "preferred_product_category": preferred_product_category,
            "shopping_frequency": shopping_frequency,
            "monthly_spending_band": monthly_spending_band,
            "previous_online_orders_90d": previous_online_orders_90d,
            "sessions_last_30_days": sessions_last_30_days,
            "average_session_duration_seconds": average_session_duration_seconds,
            "pages_viewed_per_session": pages_viewed_per_session,
            "discount_sensitivity": discount_sensitivity,
            "review_influence": review_influence,
            "payment_trust": payment_trust,
            "delivery_reliability_importance": delivery_reliability_importance,
            "return_policy_confidence": return_policy_confidence,
            "shipping_cost_sensitivity": shipping_cost_sensitivity,
            "website_usability": website_usability,
            "payment_options_satisfaction": payment_options_satisfaction,
            "brand_loyalty": brand_loyalty,
            "cart_abandonment_frequency": cart_abandonment_frequency,
            "promotion_seen_in_session": promotion_seen_in_session,
            "wishlist_usage": wishlist_usage,
            "sale_event_type": sale_event_type,
            "discount_percent_offered": effective_discount,
            "product_novelty": product_novelty,
        }

        try:
            result = predict_purchase_intention(input_profile)
            explanation = explain_prediction(input_profile)
            plan = recommend_actions(input_profile)
            pillar_report = compute_intention_pillars(input_profile)
            persona_info = classify_shopper_persona(input_profile, pillar_report)

            prob_high = result["high_intention_probability"]
            percent = explanation["probability_high_percent"]
            band = explanation["band"]

            st.divider()
            st.subheader("1. Shopping Intention Diagnostic & Shopper Persona")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Chance of buying (P High)", f"{percent:.1f}%")
            r2.metric("Predicted Intention", result["predicted_class"])
            r3.metric("Risk tier", band)
            r4.metric("Checkout Friction Risk", f"{persona_info['checkout_friction_risk']:.1f}/10")
            st.progress(min(1.0, max(0.0, float(prob_high))))

            with st.container(border=True):
                st.markdown(
                    f"Shopper Persona: {persona_info['persona']}  \n"
                    f"{persona_info['description']}"
                )

            st.subheader("2. 5-Pillar Behavioural Intention Profile (0–10 Scale)")
            bar_fig = _build_pillar_bar_figure(pillar_report["pillars"])
            st.pyplot(bar_fig, use_container_width=True)
            plt.close(bar_fig)

            with st.container(border=True):
                st.markdown(
                    f"Strongest Dimension: {persona_info['strongest_pillar']}  |  "
                    f"Primary Bottleneck: {persona_info['primary_bottleneck']}"
                )

            st.subheader(
                "3. Intention Drivers & Blockers — Why Intention Is "
                + ("Low (<50%)" if percent < 50 else "High (>50%)")
            )
            why_down, why_up = st.columns(2)
            with why_down:
                st.markdown("**Blockers Pulling Intention Down**")
                if explanation["holding_probability_down"]:
                    st.dataframe(
                        pd.DataFrame(explanation["holding_probability_down"])[
                            ["label", "your_value", "impact_pp"]
                        ].rename(
                            columns={
                                "label": "Factor",
                                "your_value": "Current Value",
                                "impact_pp": "Effect (pct-points)",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.success("No major negative blockers detected.")
            with why_up:
                st.markdown("**Drivers Pushing Intention Up**")
                if explanation["pushing_probability_up"]:
                    st.dataframe(
                        pd.DataFrame(explanation["pushing_probability_up"])[
                            ["label", "your_value", "impact_pp"]
                        ].rename(
                            columns={
                                "label": "Factor",
                                "your_value": "Current Value",
                                "impact_pp": "Effect (pct-points)",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No strong positive drivers above a typical shopper.")

            st.subheader("4. Recommended Conversion Strategy (Top Actions to Lift Intention)")
            if plan["already_near_maximum"]:
                st.success("Purchase intention is already near maximum for this shopper profile.")
            else:
                st.markdown(
                    f"**Projected Intention Lift:** `{plan['baseline_probability_percent']:.1f}%` "
                    f"→ **`{plan['projected_probability_percent']:.1f}%`** "
                    f"(`+{plan['total_gain_pp']:.1f}` percentage points)"
                )
                st.dataframe(
                    pd.DataFrame(plan["combined_plan"])[
                        ["step", "title", "step_gain_pp", "probability_after_step_percent"]
                    ].rename(
                        columns={
                            "step": "Step",
                            "title": "Recommended Action",
                            "step_gain_pp": "Intention Lift (+%)",
                            "probability_after_step_percent": "New Intention Score (%)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as exc:
            st.error(f"Input Error: {exc}")


if __name__ == "__main__":
    render_intention_analyzer()
