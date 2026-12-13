"""Comprehensive Pytest suite verifying data generation, validation, preprocessing, leakage prevention, training, and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_processing import (
    BehavioralFeatureEngineer,
    build_preprocessor,
    create_and_save_clean_csv,
    deduplicate_and_validate_base_records,
    get_transformed_feature_names,
    split_train_test_data,
    verify_no_leakage_columns,
)
from src.data_validation import (
    check_domain_and_range_validity,
    check_missing_values,
    check_target_validity,
    detect_duplicates,
    identify_constant_or_quasi_constant_features,
    load_dataset,
)
from src.generate_synthetic_data import (
    generate_base_synthetic_profiles,
    inject_raw_data_imperfections,
)
from src.predict import (
    get_sample_customer_profiles,
    load_saved_pipeline,
    predict_purchase_intention,
    validate_customer_profile,
)
from src.utils import (
    ALL_INPUT_FEATURES,
    BASE_UNIQUE_RECORDS,
    CLEAN_DATA_PATH,
    DUPLICATE_RECORDS_COUNT,
    EXPECTED_COLUMNS,
    EXPERIMENT_LOG_PATH,
    FINAL_PIPELINE_PATH,
    ID_COL,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_CLASSES,
    TARGET_COL,
    load_json,
)


def test_dataset_generation_reproducibility() -> None:
    """Running the generator twice with the same seed must produce identical DataFrames."""
    df1 = generate_base_synthetic_profiles(n_samples=250, seed=RANDOM_SEED)
    df2 = generate_base_synthetic_profiles(n_samples=250, seed=RANDOM_SEED)
    pd.testing.assert_frame_equal(df1, df2)

    raw1, miss1 = inject_raw_data_imperfections(df1, n_duplicates=10, seed=RANDOM_SEED)
    raw2, miss2 = inject_raw_data_imperfections(df2, n_duplicates=10, seed=RANDOM_SEED)
    pd.testing.assert_frame_equal(raw1, raw2)
    assert miss1 == miss2


def test_expected_columns_and_schema() -> None:
    """Verify raw and clean datasets contain the exact 27 expected columns in order."""
    raw_df = load_dataset(RAW_DATA_PATH)
    clean_df = load_dataset(CLEAN_DATA_PATH)

    assert list(raw_df.columns) == EXPECTED_COLUMNS
    assert list(clean_df.columns) == EXPECTED_COLUMNS
    assert len(ALL_INPUT_FEATURES) == 25
    assert len(EXPECTED_COLUMNS) == 27


def test_target_values_and_class_validity() -> None:
    """Verify target column has zero missing values and only valid binary labels ('Low', 'High')."""
    raw_df = load_dataset(RAW_DATA_PATH)
    target_check = check_target_validity(raw_df)
    assert target_check["valid"] is True
    assert target_check["missing_target_count"] == 0
    assert set(target_check["observed_classes"]) == set(TARGET_CLASSES)


def test_duplicate_handling_and_11000_unique_records() -> None:
    """Verify raw dataset has 11,045 rows (45 duplicates) and deduplicates to 11,000 unique profiles."""
    raw_df = load_dataset(RAW_DATA_PATH)
    dup_info = detect_duplicates(raw_df)
    assert dup_info["total_rows"] == BASE_UNIQUE_RECORDS + DUPLICATE_RECORDS_COUNT
    assert dup_info["exact_duplicate_rows"] == DUPLICATE_RECORDS_COUNT
    assert dup_info["unique_customer_ids"] == BASE_UNIQUE_RECORDS

    dedup_df = deduplicate_and_validate_base_records(raw_df)
    assert len(dedup_df) == 11000
    assert dedup_df[ID_COL].nunique() == 11000
    assert int(dedup_df.duplicated().sum()) == 0


def test_data_quality_and_domain_validity() -> None:
    """Verify domain bounds, rating scales, categorical levels, sale/discount rule, and non-constant variance."""
    raw_df = load_dataset(RAW_DATA_PATH)
    domain_report = check_domain_and_range_validity(raw_df)
    assert domain_report["total_numerical_violations"] == 0
    assert domain_report["total_rating_violations"] == 0
    assert domain_report["total_categorical_columns_with_invalid_levels"] == 0
    assert domain_report["sale_discount_inconsistencies"] == 0

    var_report = identify_constant_or_quasi_constant_features(raw_df)
    assert len(var_report["constant_features"]) == 0
    assert len(var_report["quasi_constant_features"]) == 0

    miss_df = check_missing_values(raw_df)
    assert int(miss_df.loc[miss_df["column"] == TARGET_COL, "missing_count"].iloc[0]) == 0
    assert int(miss_df.loc[miss_df["column"] == ID_COL, "missing_count"].iloc[0]) == 0

    clean_df = create_and_save_clean_csv(raw_df)
    assert len(clean_df) == 11000
    assert int(clean_df.isna().sum().sum()) == 0


def test_critical_leakage_prevention() -> None:
    """Verify train/test split disjointness (10,000 train / 1,000 test), absence of target/ID in X, and train-only fitting."""
    raw_df = load_dataset(RAW_DATA_PATH)
    dedup_df = deduplicate_and_validate_base_records(raw_df)
    X_train, X_test, y_train, y_test = split_train_test_data(dedup_df)

    # Disjoint indices check
    assert len(set(X_train.index).intersection(set(X_test.index))) == 0
    assert len(X_train) == 10000
    assert len(X_test) == 1000

    # Ensure neither target nor customer ID is in predictors
    assert TARGET_COL not in X_train.columns
    assert ID_COL not in X_train.columns
    verify_no_leakage_columns(X_train)

    # Ensure verify_no_leakage_columns raises ValueError if target or ID is injected
    bad_df = X_train.copy()
    bad_df[TARGET_COL] = "Low"
    with pytest.raises(ValueError, match="Data leakage check failed"):
        verify_no_leakage_columns(bad_df)

    bad_id_df = X_train.copy()
    bad_id_df[ID_COL] = "SYN_CUST_00001"
    with pytest.raises(ValueError, match="Data leakage check failed"):
        verify_no_leakage_columns(bad_id_df)


def test_preprocessing_and_feature_engineering_output() -> None:
    """Verify BehavioralFeatureEngineer and ColumnTransformer output valid, NaN-free matrices."""
    raw_df = load_dataset(RAW_DATA_PATH)
    dedup_df = deduplicate_and_validate_base_records(raw_df)
    X_train, X_test, y_train, _ = split_train_test_data(dedup_df)

    fe = BehavioralFeatureEngineer(add_engineered_features=True)
    X_train_fe = fe.fit_transform(X_train, y_train)
    assert X_train_fe.shape[1] == X_train.shape[1] + 5

    preprocessor = build_preprocessor(include_engineered=True, scale_numeric=True)
    X_tr_mat = preprocessor.fit_transform(X_train, y_train)
    X_te_mat = preprocessor.transform(X_test)

    assert not np.isnan(X_tr_mat).any()
    assert not np.isnan(X_te_mat).any()
    assert X_tr_mat.shape[0] == 10000
    assert X_te_mat.shape[0] == 1000
    feature_names = get_transformed_feature_names(preprocessor)

    assert X_tr_mat.shape[1] == len(feature_names)


def test_saved_artifacts_and_model_performance() -> None:
    """Verify saved pipeline, metadata, comparison table, and experiment log exist and are valid."""
    assert FINAL_PIPELINE_PATH.exists(), "Saved final_pipeline.joblib is missing."
    assert MODEL_METADATA_PATH.exists(), "Saved model_metadata.json is missing."
    assert MODEL_COMPARISON_PATH.exists(), "Saved model_comparison.csv is missing."
    assert EXPERIMENT_LOG_PATH.exists(), "Saved experiment_log.csv is missing."

    meta = load_json(MODEL_METADATA_PATH)
    assert meta["selected_model_name"] in (
        "Logistic Regression (Tuned)",
        "Decision Tree (Tuned)",
        "Random Forest (Tuned)",
        "Logistic Regression (Default)",
        "Random Forest (Default)",
    )
    assert meta["test_set_metrics"]["test_f1"] > 0.60
    assert meta["test_set_metrics"]["test_roc_auc"] > 0.75

    comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
    assert len(comp_df) >= 4


def test_prediction_output_and_probability_validity() -> None:
    """Verify single-profile prediction returns valid class labels and normalized probabilities."""
    samples = get_sample_customer_profiles()
    high_prof = samples["High-Engagement Loyal Shopper"]
    low_prof = samples["Cautious High-Friction Browser"]

    res_high = predict_purchase_intention(high_prof)
    res_low = predict_purchase_intention(low_prof)

    for res in (res_high, res_low):
        assert res["predicted_class"] in TARGET_CLASSES
        p_high = res["high_intention_probability"]
        p_low = res["low_intention_probability"]
        assert p_high is not None and p_low is not None
        assert 0.0 <= p_high <= 1.0
        assert 0.0 <= p_low <= 1.0
        assert pytest.approx(p_high + p_low, abs=1e-3) == 1.0

    # High engagement profile should have higher predicted probability than cautious browser
    assert res_high["high_intention_probability"] > res_low["high_intention_probability"]
    assert res_high["predicted_class"] == "High"
    assert res_low["predicted_class"] == "Low"


def test_input_validation_rejects_malformed_inputs() -> None:
    """Verify input validator rejects missing fields, out-of-bounds numbers, and invalid categories."""
    valid_profile = get_sample_customer_profiles()["High-Engagement Loyal Shopper"]

    # 1. Missing required key
    incomplete = dict(valid_profile)
    incomplete.pop("age")
    with pytest.raises(ValueError, match="Missing required input features"):
        validate_customer_profile(incomplete)

    # 2. Age out of range
    bad_age = dict(valid_profile, age=12)
    with pytest.raises(ValueError, match="outside permitted range"):
        validate_customer_profile(bad_age)

    # 3. Attitude rating out of 1-5 scale
    bad_rating = dict(valid_profile, payment_trust=6)
    with pytest.raises(ValueError, match="must be an integer between 1 and 5"):
        validate_customer_profile(bad_rating)

    # 4. Non-integer attitude rating
    float_rating = dict(valid_profile, discount_sensitivity=3.5)
    with pytest.raises(ValueError, match="must be an integer between 1 and 5"):
        validate_customer_profile(float_rating)

    # 5. Invalid categorical string
    bad_cat = dict(valid_profile, preferred_device="Smartwatch")
    with pytest.raises(ValueError, match="Invalid category"):
        validate_customer_profile(bad_cat)

    # 6. Inconsistent sale_event_type and discount_percent_offered pairs
    bad_no_sale_with_disc = dict(
        valid_profile, sale_event_type="No Sale", discount_percent_offered=20
    )
    with pytest.raises(ValueError, match="must be 0"):
        validate_customer_profile(bad_no_sale_with_disc)

    bad_sale_zero_disc = dict(
        valid_profile, sale_event_type="Flash Sale", discount_percent_offered=0
    )
    with pytest.raises(ValueError, match="must be greater than 0"):
        validate_customer_profile(bad_sale_zero_disc)

    # 7. Pipeline caching check
    p1 = load_saved_pipeline()
    p2 = load_saved_pipeline()
    assert p1 is p2


def test_streamlit_app_renders_and_predicts() -> None:
    """Verify the simplified Streamlit web app starts, renders without error, and runs form inference."""
    from streamlit.testing.v1 import AppTest
    from src.utils import PROJECT_ROOT

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception on startup: {at.exception}"

    # Verify the removed pages (Dataset Explorer, Model Performance, Feature Analysis, About and Limitations)
    # are no longer in the sidebar
    assert len(at.sidebar.radio) == 0

    # Submit the prediction form and verify output metrics render cleanly
    at.button[0].click().run()
    assert not at.exception, f"Streamlit prediction submission raised exception: {at.exception}"
    metric_labels = [m.label for m in at.metric]
    assert "Chance of buying (P High)" in metric_labels
    assert "Predicted Intention" in metric_labels


