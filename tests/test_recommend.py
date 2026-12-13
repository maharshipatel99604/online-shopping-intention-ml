"""Tests for the explanation / what-if action recommendation layer (src/recommend.py)."""

from __future__ import annotations

import pytest

from src.predict import get_sample_customer_profiles, predict_purchase_intention
from src.recommend import (
    ACTION_LEVERS,
    classify_shopper_persona,
    compute_intention_pillars,
    explain_prediction,
    get_reference_profile,
    probability_band,
    recommend_actions,
)
from src.utils import ALL_INPUT_FEATURES


@pytest.fixture(scope="module")
def profiles():
    return get_sample_customer_profiles()


def test_reference_profile_covers_all_features_and_is_valid() -> None:
    ref = get_reference_profile()
    assert set(ref.keys()) == set(ALL_INPUT_FEATURES)
    # The reference profile must itself be a valid model input
    result = predict_purchase_intention(ref)
    assert 0.0 <= result["high_intention_probability"] <= 1.0


def test_probability_band_boundaries() -> None:
    assert probability_band(0.10) == "Not Buying (<50%)"
    assert probability_band(0.49) == "Not Buying (<50%)"
    assert probability_band(0.50) == "Buying (>50%)"
    assert probability_band(0.85) == "Buying (>50%)"


def test_explanation_percent_matches_model_prediction(profiles) -> None:
    for profile in profiles.values():
        explanation = explain_prediction(profile)
        prediction = predict_purchase_intention(profile)
        assert explanation["probability_high"] == pytest.approx(
            prediction["high_intention_probability"], abs=1e-3
        )
        assert explanation["probability_high_percent"] == pytest.approx(
            prediction["high_intention_probability"] * 100.0, abs=0.1
        )


def test_low_probability_profile_has_reasons_that_hurt(profiles) -> None:
    explanation = explain_prediction(profiles["Cautious High-Friction Browser"])
    assert explanation["band"] == "Not Buying (<50%)"
    hurts = explanation["holding_probability_down"]
    assert len(hurts) > 0
    # Every listed factor must truly pull the probability down relative to a typical shopper
    assert all(f["impact_logodds"] < 0 for f in hurts)
    # Sorted from strongest negative effect
    impacts = [f["impact_logodds"] for f in hurts]
    assert impacts == sorted(impacts)



def test_actions_are_ranked_and_gain_matches_real_model_output(profiles) -> None:
    profile = profiles["Undecided Mid-Funnel Shopper"]
    rec = recommend_actions(profile)
    ranked = rec["ranked_actions"]
    assert len(ranked) > 0
    gains = [a["gain_pp"] for a in ranked]
    assert gains == sorted(gains, reverse=True)

    # Independently re-apply the best action and confirm the model really gives that probability
    best = ranked[0]
    lever = next(lv for lv in ACTION_LEVERS if lv["id"] == best["id"])
    modified = lever["apply"](profile)
    assert modified is not None
    direct = predict_purchase_intention(modified)["high_intention_probability"] * 100.0
    assert direct == pytest.approx(best["new_probability_percent"], abs=0.1)
    assert best["gain_pp"] > 0


def test_combined_plan_increases_probability_and_is_consistent(profiles) -> None:
    profile = profiles["Undecided Mid-Funnel Shopper"]
    rec = recommend_actions(profile)
    assert rec["projected_probability_percent"] > rec["baseline_probability_percent"]
    assert len(rec["combined_plan"]) >= 1
    # Cumulative probability must rise monotonically along the plan
    after = [s["probability_after_step_percent"] for s in rec["combined_plan"]]
    assert after == sorted(after)
    assert after[-1] == pytest.approx(rec["projected_probability_percent"], abs=0.1)
    # Plan never repeats the same action
    ids = [s["id"] for s in rec["combined_plan"]]
    assert len(ids) == len(set(ids))


def test_recommendations_reject_invalid_input(profiles) -> None:
    bad = dict(profiles["Undecided Mid-Funnel Shopper"], payment_trust=9)
    with pytest.raises(ValueError):
        explain_prediction(bad)
    with pytest.raises(ValueError):
        recommend_actions(bad)


def test_five_pillar_intention_profile_bounds_and_ordering(profiles) -> None:
    loyal = compute_intention_pillars(profiles["High-Engagement Loyal Shopper"])
    cautious = compute_intention_pillars(profiles["Cautious High-Friction Browser"])

    assert len(loyal["pillars"]) == 5
    for p in loyal["pillars"]:
        assert 0.0 <= p["score"] <= 10.0
        assert 0.0 <= p["typical_score"] <= 10.0
        assert p["level"] in {"Strong", "Moderate", "Weak"}

    # Loyal shopper must score higher across every intention pillar and have lower friction risk
    for key in loyal["scores_by_id"]:
        assert loyal["scores_by_id"][key] > cautious["scores_by_id"][key]
    assert loyal["checkout_friction_risk"] < cautious["checkout_friction_risk"]


def test_shopper_persona_classification_varies_by_behaviour(profiles) -> None:
    loyal_persona = classify_shopper_persona(profiles["High-Engagement Loyal Shopper"])
    cautious_persona = classify_shopper_persona(profiles["Cautious High-Friction Browser"])

    assert loyal_persona["persona"] == "Loyal Power Buyer"
    assert cautious_persona["persona"] == "Friction-Blocked Cart Abandoner"
    assert loyal_persona["persona"] != cautious_persona["persona"]

    # A price-sensitive shopper browsing an active Flash Sale should classify as Deal-Driven Bargain Hunter
    bargain_profile = dict(
        profiles["Undecided Mid-Funnel Shopper"],
        discount_sensitivity=5,
        sale_event_type="Flash Sale",
        discount_percent_offered=35,
        promotion_seen_in_session="Yes",
    )
    assert classify_shopper_persona(bargain_profile)["persona"] == "Deal-Driven Bargain Hunter"


def test_streamlit_predict_page_shows_percent_reasons_and_actions() -> None:
    from streamlit.testing.v1 import AppTest

    from src.utils import PROJECT_ROOT

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception, f"Intention analyzer page raised: {at.exception}"
    assert len(at.error) == 0, f"Intention analyzer page showed an error: {[e.value for e in at.error]}"
    labels = [m.label for m in at.metric]
    assert "Chance of buying (P High)" in labels
    assert "Risk tier" in labels
    assert "Checkout Friction Risk" in labels
    assert any("Shopper Persona:" in md.value for md in at.markdown)


