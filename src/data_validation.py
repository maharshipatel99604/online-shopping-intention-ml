"""Data understanding and automated data-quality validation checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils import (
    ALL_INPUT_FEATURES,
    ATTITUDE_RATING_FEATURES,
    BINARY_CATEGORIES_MAP,
    BINARY_FEATURES,
    DATA_QUALITY_REPORT_PATH,
    EXPECTED_COLUMNS,
    ID_COL,
    NOMINAL_CATEGORIES_MAP,
    NOMINAL_CATEGORICAL_FEATURES,
    NO_SALE_LABEL,
    NUMERICAL_FEATURES,
    NUMERICAL_RANGES,
    ORDINAL_CATEGORIES_MAP,
    ORDINAL_CATEGORICAL_FEATURES,
    RATING_RANGE,
    RAW_DATA_PATH,
    TARGET_CLASSES,
    TARGET_COL,
    save_json,
)


def load_dataset(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load dataset from CSV file."""
    target_path = filepath or RAW_DATA_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {target_path}")
    return pd.read_csv(target_path)


def categorize_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Categorize dataset columns into identifier, numerical, attitude ratings, ordinal, nominal, binary, and target."""
    return {
        "identifier": [c for c in [ID_COL] if c in df.columns],
        "numerical_continuous_or_count": [c for c in NUMERICAL_FEATURES if c in df.columns],
        "ordinal_attitude_ratings": [c for c in ATTITUDE_RATING_FEATURES if c in df.columns],
        "ordinal_categorical": [c for c in ORDINAL_CATEGORICAL_FEATURES if c in df.columns],
        "nominal_categorical": [c for c in NOMINAL_CATEGORICAL_FEATURES if c in df.columns],
        "binary": [c for c in BINARY_FEATURES if c in df.columns],
        "target": [c for c in [TARGET_COL] if c in df.columns],
        "unexpected_columns": [c for c in df.columns if c not in EXPECTED_COLUMNS],
        "missing_expected_columns": [c for c in EXPECTED_COLUMNS if c not in df.columns],
    }


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate missing value counts and percentages per column."""
    total_rows = len(df)
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / max(1, total_rows)) * 100.0
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dt) for dt in df.dtypes],
            "missing_count": missing_counts.values,
            "missing_percentage": np.round(missing_pct.values, 4),
        }
    )
    return summary.sort_values(by="missing_count", ascending=False).reset_index(drop=True)


def detect_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """Check for exact duplicate rows and duplicate synthetic_customer_id values."""
    exact_dup_count = int(df.duplicated(keep="first").sum())
    id_dup_count = (
        int(df.duplicated(subset=[ID_COL], keep="first").sum())
        if ID_COL in df.columns
        else 0
    )
    unique_ids = int(df[ID_COL].nunique()) if ID_COL in df.columns else 0
    return {
        "total_rows": int(len(df)),
        "exact_duplicate_rows": exact_dup_count,
        "duplicate_customer_ids": id_dup_count,
        "unique_customer_ids": unique_ids,
        "rows_after_deduplication": int(len(df) - exact_dup_count),
    }


def check_domain_and_range_validity(df: pd.DataFrame) -> Dict[str, Any]:
    """Identify out-of-range numerical/rating values and invalid categorical levels."""
    numerical_violations: Dict[str, int] = {}
    for col, (low, high) in NUMERICAL_RANGES.items():
        if col in df.columns:
            valid_series = df[col].dropna()
            out_of_bounds = int(((valid_series < low) | (valid_series > high)).sum())
            numerical_violations[col] = out_of_bounds

    rating_violations: Dict[str, int] = {}
    r_low, r_high = RATING_RANGE
    for col in ATTITUDE_RATING_FEATURES:
        if col in df.columns:
            valid_series = df[col].dropna()
            not_in_scale = int(
                ((valid_series < r_low) | (valid_series > r_high) | (valid_series % 1 != 0)).sum()
            )
            rating_violations[col] = not_in_scale

    categorical_violations: Dict[str, List[Any]] = {}
    all_cat_maps = {
        **ORDINAL_CATEGORIES_MAP,
        **NOMINAL_CATEGORIES_MAP,
        **BINARY_CATEGORIES_MAP,
    }
    for col, allowed_vals in all_cat_maps.items():
        if col in df.columns:
            observed_vals = set(df[col].dropna().unique())
            invalid_vals = sorted(list(observed_vals - set(allowed_vals)))
            if invalid_vals:
                categorical_violations[col] = invalid_vals

    # Cross-field rule: "No Sale" must have a 0% discount, every real sale event must have > 0%
    sale_discount_inconsistencies = 0
    if {"sale_event_type", "discount_percent_offered"}.issubset(df.columns):
        no_sale = df["sale_event_type"] == NO_SALE_LABEL
        has_discount = df["discount_percent_offered"] > 0
        known_sale = df["sale_event_type"].notna() & df["discount_percent_offered"].notna()
        sale_discount_inconsistencies = int((known_sale & (no_sale == has_discount)).sum())

    return {
        "numerical_out_of_range_counts": numerical_violations,
        "total_numerical_violations": int(sum(numerical_violations.values())),
        "rating_out_of_scale_counts": rating_violations,
        "total_rating_violations": int(sum(rating_violations.values())),
        "invalid_categorical_levels": categorical_violations,
        "total_categorical_columns_with_invalid_levels": len(categorical_violations),
        "sale_discount_inconsistencies": sale_discount_inconsistencies,
    }


def check_target_validity(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate target column completeness, permitted classes, and class balance."""
    if TARGET_COL not in df.columns:
        return {"valid": False, "error": f"Missing target column '{TARGET_COL}'"}

    missing_target = int(df[TARGET_COL].isna().sum())
    observed_classes = sorted(list(df[TARGET_COL].dropna().unique()))
    invalid_classes = [c for c in observed_classes if c not in TARGET_CLASSES]
    counts = df[TARGET_COL].value_counts().to_dict()
    proportions = (df[TARGET_COL].value_counts(normalize=True) * 100.0).round(2).to_dict()

    return {
        "valid": missing_target == 0 and len(invalid_classes) == 0,
        "missing_target_count": missing_target,
        "observed_classes": observed_classes,
        "invalid_classes": invalid_classes,
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "class_percentages": {str(k): float(v) for k, v in proportions.items()},
    }


def identify_constant_or_quasi_constant_features(
    df: pd.DataFrame, quasi_threshold: float = 0.99
) -> Dict[str, Any]:
    """Identify features with zero variance (constant) or >= `quasi_threshold` single-value dominance."""
    feature_cols = [c for c in ALL_INPUT_FEATURES if c in df.columns]
    constant_features: List[str] = []
    quasi_constant_features: List[str] = []
    dominance_ratios: Dict[str, float] = {}

    for col in feature_cols:
        series = df[col].dropna()
        n_unique = series.nunique()
        if n_unique <= 1:
            constant_features.append(col)
            dominance_ratios[col] = 1.0
        else:
            top_freq = float(series.value_counts(normalize=True).iloc[0])
            dominance_ratios[col] = round(top_freq, 4)
            if top_freq >= quasi_threshold:
                quasi_constant_features.append(col)

    return {
        "constant_features": constant_features,
        "quasi_constant_features": quasi_constant_features,
        "quasi_threshold": quasi_threshold,
        "top_value_dominance_ratios": dominance_ratios,
    }


def summarize_numerical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics and IQR outlier bounds for numerical and rating variables."""
    cols = [c for c in NUMERICAL_FEATURES + ATTITUDE_RATING_FEATURES if c in df.columns]
    records = []
    for col in cols:
        s = df[col].dropna()
        q25 = float(s.quantile(0.25))
        q50 = float(s.quantile(0.50))
        q75 = float(s.quantile(0.75))
        iqr = q75 - q25
        lower_fence = q25 - 1.5 * iqr
        upper_fence = q75 + 1.5 * iqr
        iqr_outliers = int(((s < lower_fence) | (s > upper_fence)).sum())

        records.append(
            {
                "feature": col,
                "count": int(s.count()),
                "missing": int(df[col].isna().sum()),
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "min": round(float(s.min()), 3),
                "q25": round(q25, 3),
                "median": round(q50, 3),
                "q75": round(q75, 3),
                "max": round(float(s.max()), 3),
                "skewness": round(float(s.skew()), 3),
                "iqr_outliers_count": iqr_outliers,
            }
        )
    return pd.DataFrame(records)


def generate_data_quality_report(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Generate a comprehensive automated data-quality report and optionally save to JSON."""
    missing_df = check_missing_values(df)
    cols_with_missing = missing_df[missing_df["missing_count"] > 0].to_dict(orient="records")
    num_summary_df = summarize_numerical_features(df)

    report: Dict[str, Any] = {
        "dimensions": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
        "column_groups": categorize_columns(df),
        "duplicates": detect_duplicates(df),
        "missing_values": {
            "total_missing_cells": int(df.isna().sum().sum()),
            "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
            "columns_with_missing": cols_with_missing,
        },
        "domain_and_range_checks": check_domain_and_range_validity(df),
        "target_validation": check_target_validity(df),
        "variance_checks": identify_constant_or_quasi_constant_features(df),
        "numerical_summary": num_summary_df.to_dict(orient="records"),
    }

    target_save_path = save_path or DATA_QUALITY_REPORT_PATH
    save_json(report, target_save_path)
    return report


if __name__ == "__main__":
    raw_df = load_dataset()
    dq_report = generate_data_quality_report(raw_df)
    print("=== AUTOMATED DATA QUALITY REPORT ===")
    print(f"Dimensions: {dq_report['dimensions']['rows']} rows x {dq_report['dimensions']['columns']} columns")
    print(f"Duplicates: {dq_report['duplicates']}")
    print(f"Total missing cells: {dq_report['missing_values']['total_missing_cells']}")
    print(f"Target validation: {dq_report['target_validation']}")
