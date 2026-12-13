"""Data cleaning, feature engineering, feature selection analysis, and Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.utils import (
    ALL_INPUT_FEATURES,
    ATTITUDE_RATING_FEATURES,
    BINARY_CATEGORIES_MAP,
    BINARY_FEATURES,
    CLEAN_DATA_PATH,
    ENGINEERED_FEATURES,
    ID_COL,
    NOMINAL_CATEGORIES_MAP,
    NOMINAL_CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    ORDINAL_CATEGORIES_MAP,
    ORDINAL_CATEGORICAL_FEATURES,
    RANDOM_SEED,
    TARGET_CLASSES,
    TARGET_COL,
    TARGET_MAP,
    TEST_SIZE,
)


def deduplicate_and_validate_base_records(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate records and validate target completeness without leaking statistical parameters.

    Cleaning Decisions:
    1. Target column (`purchase_intention`) is verified to have 0 missing values and only valid labels.
       We never impute target values.
    2. Exact duplicate rows (and any duplicate `synthetic_customer_id` entries) are removed while
       retaining the first occurrence, restoring the 11,000 unique synthetic customer profiles.
    3. Valid numerical observations with high values (e.g., long browsing sessions or frequent orders)
       are preserved because they represent genuine behavioral signals rather than corrupt data.
    """
    if TARGET_COL not in raw_df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' is missing from dataset.")

    if raw_df[TARGET_COL].isna().any():
        raise ValueError("Target column contains missing values; target imputation is strictly prohibited.")

    invalid_targets = set(raw_df[TARGET_COL].unique()) - set(TARGET_CLASSES)
    if invalid_targets:
        raise ValueError(f"Invalid target classes detected: {invalid_targets}")

    df_dedup = raw_df.drop_duplicates(keep="first").copy()
    if ID_COL in df_dedup.columns:
        df_dedup = df_dedup.drop_duplicates(subset=[ID_COL], keep="first").copy()

    df_dedup = df_dedup.reset_index(drop=True)
    return df_dedup


def verify_no_leakage_columns(X: pd.DataFrame) -> None:
    """Assert that predictor matrix X excludes target, identifiers, and any hidden propensity columns."""
    forbidden_cols = {
        TARGET_COL,
        ID_COL,
        "prob_high",
        "latent_logit",
        "latent_propensity",
        "target_probability",
    }
    present_forbidden = forbidden_cols.intersection(set(X.columns))
    if present_forbidden:
        raise ValueError(f"Data leakage check failed! Forbidden columns in X: {present_forbidden}")


def split_train_test_data(
    df_dedup: pd.DataFrame,
    test_size: int | float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train-test split (10,000 training / 1,000 test records) after removing ID and target."""
    feature_cols = [c for c in ALL_INPUT_FEATURES if c in df_dedup.columns]
    X = df_dedup[feature_cols].copy()
    verify_no_leakage_columns(X)

    y = df_dedup[TARGET_COL].map(TARGET_MAP).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def create_and_save_clean_csv(
    raw_df: pd.DataFrame,
    output_path: Optional[Path] = None,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create the cleaned 11,000-record dataset CSV using strictly training-set imputation statistics.

    To ensure zero data leakage into the saved cleaned dataset (`online_shopping_intention_clean.csv`),
    median and mode imputation parameters are learned exclusively from the 10,000-record stratified training split
    and then applied to produce the complete cleaned table.
    """
    df_dedup = deduplicate_and_validate_base_records(raw_df)
    X_train, _, _, _ = split_train_test_data(df_dedup, random_state=random_state)

    clean_df = df_dedup.copy()
    num_and_rating_cols = NUMERICAL_FEATURES + ATTITUDE_RATING_FEATURES
    cat_cols = ORDINAL_CATEGORICAL_FEATURES + NOMINAL_CATEGORICAL_FEATURES + BINARY_FEATURES

    for col in num_and_rating_cols:
        if col in clean_df.columns and clean_df[col].isna().any():
            train_median = float(X_train[col].median())
            clean_df[col] = clean_df[col].fillna(train_median)
            if col in ATTITUDE_RATING_FEATURES or col in (
                "age",
                "previous_online_orders_90d",
                "sessions_last_30_days",
            ):
                clean_df[col] = clean_df[col].round().astype(int)

    for col in cat_cols:
        if col in clean_df.columns and clean_df[col].isna().any():
            train_mode = str(X_train[col].mode(dropna=True).iloc[0])
            clean_df[col] = clean_df[col].fillna(train_mode)

    target_path = output_path or CLEAN_DATA_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(target_path, index=False)
    return clean_df


class BehavioralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature engineering transformer that learns imputation fallbacks on training data only.

    Engineered Features:
    1. `engagement_intensity_index`: pages_viewed_per_session * log1p(average_session_duration_seconds)
       Rationale: Captures combined browsing depth and time investment per session.
    2. `trust_and_usability_score`: Mean of payment_trust, return_policy_confidence, website_usability,
       and payment_options_satisfaction.
       Rationale: Aggregates multi-dimensional platform confidence into a reliable composite index.
    3. `price_promo_affinity_score`: discount_sensitivity * (1.5 if promotion_seen_in_session == 'Yes' else 1.0)
       Rationale: Models the interaction between shopper discount sensitivity and active session promotions.
    4. `friction_vulnerability_score`: shipping_cost_sensitivity + (6 - return_policy_confidence)
       Rationale: Quantifies sensitivity to delivery costs compounded by low confidence in return policies.
    5. `orders_per_session_ratio`: previous_online_orders_90d / (sessions_last_30_days * 3.0 + 1.0)
       Rationale: Estimates historical conversion efficiency relative to browsing session volume.
    """

    def __init__(self, add_engineered_features: bool = True) -> None:
        self.add_engineered_features = add_engineered_features

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None) -> "BehavioralFeatureEngineer":
        df = self._ensure_dataframe(X)
        self.medians_: Dict[str, float] = {}
        for col in NUMERICAL_FEATURES + ATTITUDE_RATING_FEATURES:
            if col in df.columns:
                self.medians_[col] = float(df[col].median())
        self.promo_mode_: str = (
            str(df["promotion_seen_in_session"].mode(dropna=True).iloc[0])
            if "promotion_seen_in_session" in df.columns
            and not df["promotion_seen_in_session"].dropna().empty
            else "No"
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_dataframe(X).copy()
        verify_no_leakage_columns(df)

        if not self.add_engineered_features:
            return df

        def _safe_num(col_name: str) -> pd.Series:
            fallback = self.medians_.get(col_name, 0.0)
            return pd.to_numeric(df[col_name], errors="coerce").fillna(fallback)

        pages = _safe_num("pages_viewed_per_session")
        duration = np.maximum(0.0, _safe_num("average_session_duration_seconds"))
        orders_90d = _safe_num("previous_online_orders_90d")
        sessions_30d = np.maximum(0.0, _safe_num("sessions_last_30_days"))

        pay_trust = _safe_num("payment_trust")
        ret_conf = _safe_num("return_policy_confidence")
        web_usability = _safe_num("website_usability")
        pay_opt_sat = _safe_num("payment_options_satisfaction")
        disc_sens = _safe_num("discount_sensitivity")
        ship_sens = _safe_num("shipping_cost_sensitivity")

        promo_series = df["promotion_seen_in_session"].fillna(self.promo_mode_)
        promo_multiplier = np.where(promo_series == "Yes", 1.5, 1.0)

        df["engagement_intensity_index"] = np.round(pages * np.log1p(duration), 4)
        df["trust_and_usability_score"] = np.round(
            (pay_trust + ret_conf + web_usability + pay_opt_sat) / 4.0, 4
        )
        df["price_promo_affinity_score"] = np.round(disc_sens * promo_multiplier, 4)
        df["friction_vulnerability_score"] = np.round(ship_sens + (6.0 - ret_conf), 4)
        df["orders_per_session_ratio"] = np.round(
            orders_90d / (sessions_30d * 3.0 + 1.0), 4
        )
        return df

    @staticmethod
    def _ensure_dataframe(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        raise TypeError("BehavioralFeatureEngineer expects a pandas DataFrame input.")


def build_preprocessor(
    include_engineered: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a complete Scikit-learn preprocessing pipeline using ColumnTransformer.

    All imputers, encoders, and scalers are fitted exclusively on training folds.
    """
    numeric_cols = list(NUMERICAL_FEATURES) + (
        list(ENGINEERED_FEATURES) if include_engineered else []
    )
    rating_cols = list(ATTITUDE_RATING_FEATURES)
    ordinal_cols = list(ORDINAL_CATEGORICAL_FEATURES)
    nominal_cols = list(NOMINAL_CATEGORICAL_FEATURES)
    binary_cols = list(BINARY_FEATURES)

    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)

    rating_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        rating_steps.append(("scaler", StandardScaler()))
    rating_transformer = Pipeline(steps=rating_steps)

    ordinal_categories = [ORDINAL_CATEGORIES_MAP[c] for c in ordinal_cols]
    ordinal_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                categories=ordinal_categories,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ]
    if scale_numeric:
        ordinal_steps.append(("scaler", StandardScaler()))
    ordinal_transformer = Pipeline(steps=ordinal_steps)

    nominal_categories = [NOMINAL_CATEGORIES_MAP[c] for c in nominal_cols]
    nominal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=nominal_categories,
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    binary_categories = [BINARY_CATEGORIES_MAP[c] for c in binary_cols]
    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=binary_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("rating", rating_transformer, rating_cols),
            ("ord", ordinal_transformer, ordinal_cols),
            ("nom", nominal_transformer, nominal_cols),
            ("bin", binary_transformer, binary_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    full_preprocessor = Pipeline(
        steps=[
            (
                "feature_engineer",
                BehavioralFeatureEngineer(add_engineered_features=include_engineered),
            ),
            ("column_transformer", col_transformer),
            ("variance_filter", VarianceThreshold(threshold=0.0)),
        ]
    )
    return full_preprocessor


def get_transformed_feature_names(fitted_preprocessor: Pipeline) -> List[str]:
    """Extract human-readable feature names after ColumnTransformer and VarianceThreshold."""
    col_transformer: ColumnTransformer = fitted_preprocessor.named_steps["column_transformer"]
    var_filter: VarianceThreshold = fitted_preprocessor.named_steps["variance_filter"]
    raw_names = list(col_transformer.get_feature_names_out())
    support_mask = var_filter.get_support()
    return [name for name, keep in zip(raw_names, support_mask) if keep]


def analyze_feature_relevance_on_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute Mutual Information and standardized variance on training data only for feature selection justification."""
    preprocessor = build_preprocessor(include_engineered=True, scale_numeric=True)
    X_train_transformed = preprocessor.fit_transform(X_train, y_train)
    feature_names = get_transformed_feature_names(preprocessor)

    mi_scores = mutual_info_classif(
        X_train_transformed, y_train, random_state=random_state
    )
    variances = np.var(X_train_transformed, axis=0)

    mi_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mutual_information": np.round(mi_scores, 5),
            "post_transform_variance": np.round(variances, 4),
        }
    ).sort_values(by="mutual_information", ascending=False).reset_index(drop=True)
    return mi_df


if __name__ == "__main__":
    from src.data_validation import load_dataset

    raw = load_dataset()
    clean = create_and_save_clean_csv(raw)
    print(f"Saved clean dataset to {CLEAN_DATA_PATH} with shape: {clean.shape}")
    print(f"Remaining missing values in clean CSV: {clean.isna().sum().sum()}")
    X_tr, X_te, y_tr, y_te = split_train_test_data(
        deduplicate_and_validate_base_records(raw)
    )
    print(f"Train shape: {X_tr.shape}, Test shape: {X_te.shape}")
    mi_table = analyze_feature_relevance_on_train(X_tr, y_tr)
    print("Top 10 features by Mutual Information on training set:")
    print(mi_table.head(10))
