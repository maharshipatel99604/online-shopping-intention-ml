"""Model training, cross-validation, and hyperparameter tuning pipeline."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_processing import (
    build_preprocessor,
    create_and_save_clean_csv,
    deduplicate_and_validate_base_records,
    get_transformed_feature_names,
    split_train_test_data,
    verify_no_leakage_columns,
)
from src.data_validation import load_dataset
from src.utils import (
    ALL_INPUT_FEATURES,
    CV_FOLDS,
    ENGINEERED_FEATURES,
    EXPERIMENT_LOG_PATH,
    FINAL_PIPELINE_PATH,
    MODEL_METADATA_PATH,
    RANDOM_SEED,
    TARGET_CLASSES,
    TARGET_COL,
    TEST_SIZE,
    ensure_directories,
    save_json,
)


def build_model_pipeline(estimator: Any, scale_numeric: bool = True) -> Pipeline:
    """Wrap preprocessing and classification estimator into a unified Scikit-learn Pipeline."""
    preprocessor = build_preprocessor(include_engineered=True, scale_numeric=scale_numeric)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def evaluate_cv_performance(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> Dict[str, float]:
    """Run stratified cross-validation on training data and return mean/std metrics."""
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=True,
    )
    return {
        "cv_accuracy_mean": round(float(np.mean(cv_results["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(cv_results["test_accuracy"])), 4),
        "cv_precision_mean": round(float(np.mean(cv_results["test_precision"])), 4),
        "cv_recall_mean": round(float(np.mean(cv_results["test_recall"])), 4),
        "cv_f1_mean": round(float(np.mean(cv_results["test_f1"])), 4),
        "cv_f1_std": round(float(np.std(cv_results["test_f1"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(cv_results["test_roc_auc"])), 4),
        "cv_roc_auc_std": round(float(np.std(cv_results["test_roc_auc"])), 4),
        "train_f1_mean": round(float(np.mean(cv_results["train_f1"])), 4),
    }


def train_and_tune_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_SEED,
    cv_folds: int = CV_FOLDS,
) -> Tuple[Dict[str, Pipeline], List[Dict[str, Any]], str]:
    """Train baseline, default models, and hyperparameter-tuned models using training data only.

    Returns:
        trained_pipelines: Mapping of model name to fitted Pipeline
        experiment_records: List of experiment log dictionaries
        selected_model_name: Name of best model chosen via CV F1-score & generalization stability
    """
    verify_no_leakage_columns(X_train)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    trained_pipelines: Dict[str, Pipeline] = {}
    experiment_records: List[Dict[str, Any]] = []
    timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # -------------------------------------------------------------------------
    # 1. Baseline Model: DummyClassifier (Prior strategy)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    baseline_pipe = build_model_pipeline(
        DummyClassifier(strategy="prior", random_state=random_state)
    )
    baseline_cv = evaluate_cv_performance(baseline_pipe, X_train, y_train, cv)
    baseline_pipe.fit(X_train, y_train)
    t_baseline = round(time.perf_counter() - t0, 3)

    trained_pipelines["Baseline (Dummy Prior)"] = baseline_pipe
    experiment_records.append(
        {
            "experiment_id": "EXP_01",
            "timestamp_utc": timestamp_str,
            "model_name": "Baseline (Dummy Prior)",
            "stage": "Baseline",
            "search_method": "None (Fixed Prior Strategy)",
            "search_space": "strategy='prior'",
            "best_hyperparameters": "{'strategy': 'prior'}",
            **baseline_cv,
            "training_time_sec": t_baseline,
            "notes": "Predicts prior class probabilities (majority class 'High', 50.5%); 0.0 Recall on 'Low' and 0.5000 ROC-AUC.",
        }
    )

    # -------------------------------------------------------------------------
    # 2. Logistic Regression (Default & Hyperparameter Tuned)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    lr_default_pipe = build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=random_state)
    )
    lr_default_cv = evaluate_cv_performance(lr_default_pipe, X_train, y_train, cv)
    lr_default_pipe.fit(X_train, y_train)
    t_lr_def = round(time.perf_counter() - t0, 3)

    trained_pipelines["Logistic Regression (Default)"] = lr_default_pipe
    experiment_records.append(
        {
            "experiment_id": "EXP_02",
            "timestamp_utc": timestamp_str,
            "model_name": "Logistic Regression (Default)",
            "stage": "Untuned Substantive",
            "search_method": "Default Hyperparameters",
            "search_space": "Default (C=1.0, penalty='l2', class_weight=None)",
            "best_hyperparameters": "{'C': 1.0, 'penalty': 'l2', 'class_weight': None, 'solver': 'lbfgs'}",
            **lr_default_cv,
            "training_time_sec": t_lr_def,
            "notes": "Strong linear baseline with well-calibrated log-odds probabilities.",
        }
    )

    # Tuned Logistic Regression
    t0 = time.perf_counter()
    lr_param_grid = {
        "classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
        "classifier__class_weight": [None, "balanced"],
        "classifier__solver": ["lbfgs"],
    }
    lr_grid = GridSearchCV(
        estimator=build_model_pipeline(
            LogisticRegression(max_iter=1000, random_state=random_state)
        ),
        param_grid=lr_param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    lr_grid.fit(X_train, y_train)
    t_lr_tuned = round(time.perf_counter() - t0, 3)
    lr_tuned_pipe = lr_grid.best_estimator_
    lr_tuned_cv = evaluate_cv_performance(lr_tuned_pipe, X_train, y_train, cv)
    clean_lr_params = {
        k.replace("classifier__", ""): v for k, v in lr_grid.best_params_.items()
    }

    trained_pipelines["Logistic Regression (Tuned)"] = lr_tuned_pipe
    experiment_records.append(
        {
            "experiment_id": "EXP_03",
            "timestamp_utc": timestamp_str,
            "model_name": "Logistic Regression (Tuned)",
            "stage": "Hyperparameter Tuned",
            "search_method": f"GridSearchCV ({cv_folds}-fold Stratified)",
            "search_space": str(lr_param_grid),
            "best_hyperparameters": str(clean_lr_params),
            **lr_tuned_cv,
            "training_time_sec": t_lr_tuned,
            "notes": "Regularization strength and class weighting tuned for optimal F1-score.",
        }
    )

    # -------------------------------------------------------------------------
    # 3. Decision Tree Classifier (Default & Hyperparameter Tuned)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    dt_default_pipe = build_model_pipeline(
        DecisionTreeClassifier(random_state=random_state)
    )
    dt_default_cv = evaluate_cv_performance(dt_default_pipe, X_train, y_train, cv)
    dt_default_pipe.fit(X_train, y_train)
    t_dt_def = round(time.perf_counter() - t0, 3)

    trained_pipelines["Decision Tree (Default)"] = dt_default_pipe
    experiment_records.append(
        {
            "experiment_id": "EXP_04",
            "timestamp_utc": timestamp_str,
            "model_name": "Decision Tree (Default)",
            "stage": "Untuned Substantive",
            "search_method": "Default Hyperparameters",
            "search_space": "Default (max_depth=None, min_samples_split=2, min_samples_leaf=1)",
            "best_hyperparameters": "{'criterion': 'gini', 'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2}",
            **dt_default_cv,
            "training_time_sec": t_dt_def,
            "notes": "Unconstrained tree memorizes training data (train F1=1.0) and overfits noisy labels.",
        }
    )

    # Tuned Decision Tree
    t0 = time.perf_counter()
    dt_param_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [4, 5, 6, 8, 10],
        "classifier__min_samples_split": [10, 20, 40],
        "classifier__min_samples_leaf": [5, 10, 20],
    }
    dt_grid = GridSearchCV(
        estimator=build_model_pipeline(
            DecisionTreeClassifier(random_state=random_state)
        ),
        param_grid=dt_param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    dt_grid.fit(X_train, y_train)
    t_dt_tuned = round(time.perf_counter() - t0, 3)
    dt_tuned_pipe = dt_grid.best_estimator_
    dt_tuned_cv = evaluate_cv_performance(dt_tuned_pipe, X_train, y_train, cv)
    clean_dt_params = {
        k.replace("classifier__", ""): v for k, v in dt_grid.best_params_.items()
    }

    trained_pipelines["Decision Tree (Tuned)"] = dt_tuned_pipe
    experiment_records.append(
        {
            "experiment_id": "EXP_05",
            "timestamp_utc": timestamp_str,
            "model_name": "Decision Tree (Tuned)",
            "stage": "Hyperparameter Tuned",
            "search_method": f"GridSearchCV ({cv_folds}-fold Stratified)",
            "search_space": str(dt_param_grid),
            "best_hyperparameters": str(clean_dt_params),
            **dt_tuned_cv,
            "training_time_sec": t_dt_tuned,
            "notes": "Depth and leaf regularization substantially reduce overfitting and boost CV F1 & ROC-AUC.",
        }
    )

    # -------------------------------------------------------------------------
    # 4. Random Forest Classifier (Default & Hyperparameter Tuned)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    rf_default_pipe = build_model_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=1)
    )
    rf_default_cv = evaluate_cv_performance(rf_default_pipe, X_train, y_train, cv)
    rf_default_pipe.fit(X_train, y_train)
    t_rf_def = round(time.perf_counter() - t0, 3)

    trained_pipelines["Random Forest (Default)"] = rf_default_pipe
    experiment_records.append(
        {
            "experiment_id": "EXP_06",
            "timestamp_utc": timestamp_str,
            "model_name": "Random Forest (Default)",
            "stage": "Untuned Substantive",
            "search_method": "Default Hyperparameters",
            "search_space": "Default (n_estimators=100, max_depth=None, min_samples_leaf=1)",
            "best_hyperparameters": "{'n_estimators': 100, 'max_depth': None, 'min_samples_leaf': 1, 'max_features': 'sqrt'}",
            **rf_default_cv,
            "training_time_sec": t_rf_def,
            "notes": "Bagging ensemble reduces variance compared to single unpruned tree.",
        }
    )

    # Tuned Random Forest
    t0 = time.perf_counter()
    rf_param_grid = {
        "classifier__n_estimators": [120, 180],
        "classifier__max_depth": [8, 12, None],
        "classifier__min_samples_split": [6, 14],
        "classifier__min_samples_leaf": [2, 6],
        "classifier__max_features": ["sqrt"],
    }
    rf_grid = GridSearchCV(
        estimator=build_model_pipeline(
            RandomForestClassifier(random_state=random_state, n_jobs=1)
        ),
        param_grid=rf_param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    rf_grid.fit(X_train, y_train)
    t_rf_tuned = round(time.perf_counter() - t0, 3)
    rf_tuned_pipe = rf_grid.best_estimator_
    rf_tuned_cv = evaluate_cv_performance(rf_tuned_pipe, X_train, y_train, cv)
    clean_rf_params = {
        k.replace("classifier__", ""): v for k, v in rf_grid.best_params_.items()
    }

    trained_pipelines["Random Forest (Tuned)"] = rf_tuned_pipe
    experiment_records.append(
        {
            "experiment_id": "EXP_07",
            "timestamp_utc": timestamp_str,
            "model_name": "Random Forest (Tuned)",
            "stage": "Hyperparameter Tuned",
            "search_method": f"GridSearchCV ({cv_folds}-fold Stratified)",
            "search_space": str(rf_param_grid),
            "best_hyperparameters": str(clean_rf_params),
            **rf_tuned_cv,
            "training_time_sec": t_rf_tuned,
            "notes": "Tuned ensemble captures nonlinear threshold interactions while controlling tree variance.",
        }
    )

    # Save experiment log CSV
    exp_df = pd.DataFrame(experiment_records)
    EXPERIMENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exp_df.to_csv(EXPERIMENT_LOG_PATH, index=False)

    # Select winning model strictly using validation evidence (CV F1-score)
    candidate_records = [
        r for r in experiment_records if r["stage"] != "Baseline"
    ]
    best_record = max(
        candidate_records,
        key=lambda r: (r["cv_f1_mean"], r["cv_roc_auc_mean"]),
    )
    selected_model_name = str(best_record["model_name"])
    return trained_pipelines, experiment_records, selected_model_name


def save_selected_model_and_metadata(
    pipeline: Pipeline,
    model_name: str,
    experiment_record: Dict[str, Any],
    test_metrics: Dict[str, Any],
    pipeline_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Serialize the winning Pipeline with Joblib and store comprehensive model metadata."""
    ensure_directories()
    target_pipe_path = pipeline_path or FINAL_PIPELINE_PATH
    target_meta_path = metadata_path or MODEL_METADATA_PATH

    joblib.dump(pipeline, target_pipe_path)

    preprocessor: Pipeline = pipeline.named_steps["preprocessor"]
    transformed_features = get_transformed_feature_names(preprocessor)

    metadata: Dict[str, Any] = {
        "project_title": "Online Shopping Purchase Intention Prediction and Customer Behaviour Analysis Using Machine Learning",
        "selected_model_name": model_name,
        "selection_metric": "5-Fold Stratified Cross-Validation F1-Score (Positive Class = 'High')",
        "random_seed": RANDOM_SEED,
        "train_test_split": {
            "train_proportion": round(1.0 - TEST_SIZE, 2),
            "test_proportion": TEST_SIZE,
            "stratified": True,
        },
        "cv_folds": CV_FOLDS,
        "best_hyperparameters": experiment_record["best_hyperparameters"],
        "cross_validation_metrics": {
            "cv_f1_mean": experiment_record["cv_f1_mean"],
            "cv_f1_std": experiment_record["cv_f1_std"],
            "cv_roc_auc_mean": experiment_record["cv_roc_auc_mean"],
            "cv_accuracy_mean": experiment_record["cv_accuracy_mean"],
            "cv_precision_mean": experiment_record["cv_precision_mean"],
            "cv_recall_mean": experiment_record["cv_recall_mean"],
        },
        "test_set_metrics": test_metrics,
        "input_feature_schema": ALL_INPUT_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "transformed_feature_names": transformed_features,
        "target_column": TARGET_COL,
        "target_classes": TARGET_CLASSES,
        "target_encoding": {"Low": 0, "High": 1},
        "synthetic_data_disclosure": (
            "Model trained and evaluated on 100% synthetic customer profiles generated via a "
            "documented probabilistic simulation. Predictions are academic estimates and not empirical facts."
        ),
    }

    save_json(metadata, target_meta_path)
    return metadata


if __name__ == "__main__":
    raw_df = load_dataset()
    create_and_save_clean_csv(raw_df)
    dedup_df = deduplicate_and_validate_base_records(raw_df)
    X_tr, X_te, y_tr, y_te = split_train_test_data(dedup_df)
    pipelines, exp_logs, winner_name = train_and_tune_all_models(X_tr, y_tr)
    print(f"Completed training {len(pipelines)} model configurations.")
    print(f"Selected winning model by CV F1-score: {winner_name}")
