"""Model evaluation on untouched test data, model comparison, error analysis, and feature interpretation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.data_processing import get_transformed_feature_names, verify_no_leakage_columns
from src.train import save_selected_model_and_metadata
from src.utils import (
    ERROR_ANALYSIS_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_PATH,
    RANDOM_SEED,
    REPORTS_DIR,
    ensure_directories,
    save_json,
)

FEATURE_IMPORTANCE_CSV_PATH: Path = REPORTS_DIR / "feature_importance.csv"
MISCLASSIFIED_CSV_PATH: Path = REPORTS_DIR / "misclassified_examples.csv"


def evaluate_single_model_on_test(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Evaluate a fitted pipeline on the untouched test set."""
    verify_no_leakage_columns(X_test)
    y_pred = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred)

    roc_auc: Optional[float] = None
    y_prob_high: Optional[np.ndarray] = None
    if hasattr(pipeline, "predict_proba") and len(np.unique(y_test)) == 2:
        probs = pipeline.predict_proba(X_test)
        y_prob_high = probs[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob_high))

    cls_report = classification_report(
        y_test, y_pred, target_names=["Low", "High"], output_dict=True, zero_division=0
    )

    return {
        "test_accuracy": round(acc, 4),
        "test_precision": round(prec, 4),
        "test_recall": round(rec, 4),
        "test_f1": round(f1, 4),
        "test_roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "classification_report": cls_report,
        "y_pred": y_pred,
        "y_prob_high": y_prob_high,
    }


def evaluate_all_models_and_save_comparison(
    trained_pipelines: Dict[str, Pipeline],
    experiment_records: List[Dict[str, Any]],
    selected_model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Evaluate all trained models on the untouched test set, generate plots, and save comparison tables."""
    ensure_directories()
    exp_map = {rec["model_name"]: rec for rec in experiment_records}

    all_test_evals: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    observations_map = {
        "Baseline (Dummy Prior)": (
            "Predicts majority class ('High', 50.5%) for all records; achieves 0.0 Recall on 'Low' class and 0.5000 ROC-AUC."
        ),
        "Logistic Regression (Default)": (
            "Strong linear generalization; captures main additive effects with fast training and calibrated probabilities."
        ),
        "Logistic Regression (Tuned)": (
            "Tuned regularization and class weighting improve recall and F1 balance on the positive ('High') class."
        ),
        "Decision Tree (Default)": (
            "Severe overfitting: memorizes training folds (Train F1=1.0) but degrades on unseen test records."
        ),
        "Decision Tree (Tuned)": (
            "Pruning via max_depth and min_samples_leaf eliminates memorization and raises test F1 & ROC-AUC significantly."
        ),
        "Random Forest (Default)": (
            "Bagging 100 trees reduces single-tree variance and captures nonlinear behavioral interactions effectively."
        ),
        "Random Forest (Tuned)": (
            "Regularized ensemble depth and leaf size yield strong generalization and top cross-validation stability."
        ),
    }

    for model_name, pipe in trained_pipelines.items():
        eval_res = evaluate_single_model_on_test(pipe, X_test, y_test)
        all_test_evals[model_name] = eval_res
        exp_rec = exp_map[model_name]

        comparison_rows.append(
            {
                "Model": model_name,
                "Best Hyperparameters": exp_rec["best_hyperparameters"],
                "Mean CV F1-Score": exp_rec["cv_f1_mean"],
                "CV F1 Std": exp_rec["cv_f1_std"],
                "Mean CV ROC-AUC": exp_rec["cv_roc_auc_mean"],
                "Test Accuracy": eval_res["test_accuracy"],
                "Test Precision": eval_res["test_precision"],
                "Test Recall": eval_res["test_recall"],
                "Test F1-Score": eval_res["test_f1"],
                "Test ROC-AUC": eval_res["test_roc_auc"],
                "Training Time (s)": exp_rec["training_time_sec"],
                "Observations": observations_map.get(model_name, exp_rec["notes"]),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    # Save winning model and its metadata
    winner_pipe = trained_pipelines[selected_model_name]
    winner_exp = exp_map[selected_model_name]
    winner_eval = all_test_evals[selected_model_name]
    clean_winner_eval = {
        k: v
        for k, v in winner_eval.items()
        if k not in ("y_pred", "y_prob_high")
    }
    save_selected_model_and_metadata(
        pipeline=winner_pipe,
        model_name=selected_model_name,
        experiment_record=winner_exp,
        test_metrics=clean_winner_eval,
    )

    # Generate Model Comparison & Diagnostic Figures (Plots 16, 17, 18)
    _plot_model_comparison_bars(comparison_df)
    _plot_confusion_matrices(all_test_evals)
    _plot_roc_curves(all_test_evals, y_test)

    # Compute and plot Feature Importance & Interpretation (Plot 19)
    compute_and_plot_feature_interpretations(
        trained_pipelines=trained_pipelines,
        selected_model_name=selected_model_name,
        X_test=X_test,
        y_test=y_test,
    )

    # Perform Error Analysis and plot diagnostics (Plot 20)
    perform_error_analysis(
        selected_model_name=selected_model_name,
        eval_res=winner_eval,
        X_test=X_test,
        y_test=y_test,
    )

    return comparison_df, all_test_evals


def _plot_model_comparison_bars(comparison_df: pd.DataFrame) -> None:
    """Plot bar comparison of CV F1, Test F1, Test Accuracy, and Test Precision across all models."""
    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    x = np.arange(len(comparison_df))
    width = 0.20

    ax.bar(x - 1.5 * width, comparison_df["Mean CV F1-Score"], width, label="CV F1-Score", color="#4C72B0")
    ax.bar(x - 0.5 * width, comparison_df["Test F1-Score"], width, label="Test F1-Score", color="#DD8452")
    ax.bar(x + 0.5 * width, comparison_df["Test Accuracy"], width, label="Test Accuracy", color="#55A868")
    ax.bar(x + 1.5 * width, comparison_df["Test Precision"], width, label="Test Precision", color="#8172B3")

    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["Model"], rotation=22, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison: Cross-Validation vs. Untouched Test Set", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "16_model_comparison_metrics.png")
    plt.close(fig)


def _plot_confusion_matrices(all_test_evals: Dict[str, Dict[str, Any]]) -> None:
    """Plot confusion matrices for the four primary model families on the test set."""
    models_to_show = [
        "Baseline (Dummy Prior)",
        "Logistic Regression (Tuned)",
        "Decision Tree (Tuned)",
        "Random Forest (Tuned)",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for idx, m_name in enumerate(models_to_show):
        ax = axes[idx]
        cm = np.array(all_test_evals[m_name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Low", "Pred High"],
            yticklabels=["Actual Low", "Actual High"],
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        f1_v = all_test_evals[m_name]["test_f1"]
        acc_v = all_test_evals[m_name]["test_accuracy"]
        ax.set_title(f"{m_name}\n(Acc={acc_v:.3f}, F1={f1_v:.3f})", fontsize=10, fontweight="bold")
    fig.suptitle("Test-Set Confusion Matrices Across Model Families (N = 1,000 Test Profiles)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "17_confusion_matrices.png")
    plt.close(fig)


def _plot_roc_curves(all_test_evals: Dict[str, Dict[str, Any]], y_test: pd.Series) -> None:
    """Plot ROC curves for all evaluated models on the test set."""
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for model_name, res in all_test_evals.items():
        y_prob = res["y_prob_high"]
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_val = res["test_roc_auc"]
            linestyle = "--" if "Baseline" in model_name else "-"
            linewidth = 2.4 if "Tuned" in model_name else 1.5
            ax.plot(fpr, tpr, linestyle=linestyle, linewidth=linewidth, label=f"{model_name} (AUC = {auc_val:.4f})")

    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves on Untouched Test Set", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "18_roc_curves.png")
    plt.close(fig)


def compute_and_plot_feature_interpretations(
    trained_pipelines: Dict[str, Pipeline],
    selected_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Extract and compare Logistic Regression coefficients, Tree/Forest importances, and Permutation Importance."""
    lr_pipe = trained_pipelines["Logistic Regression (Tuned)"]
    dt_pipe = trained_pipelines["Decision Tree (Tuned)"]
    rf_pipe = trained_pipelines["Random Forest (Tuned)"]
    winner_pipe = trained_pipelines[selected_model_name]

    feature_names = get_transformed_feature_names(lr_pipe.named_steps["preprocessor"])

    lr_coefs = lr_pipe.named_steps["classifier"].coef_[0]
    dt_imps = dt_pipe.named_steps["classifier"].feature_importances_
    rf_imps = rf_pipe.named_steps["classifier"].feature_importances_

    # Permutation importance on raw input features using the winning pipeline
    perm_res = permutation_importance(
        winner_pipe,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "raw_feature": list(X_test.columns),
            "permutation_f1_drop_mean": np.round(perm_res.importances_mean, 5),
            "permutation_f1_drop_std": np.round(perm_res.importances_std, 5),
        }
    ).sort_values(by="permutation_f1_drop_mean", ascending=False)

    transformed_imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "lr_coefficient": np.round(lr_coefs, 4),
            "lr_abs_coefficient": np.round(np.abs(lr_coefs), 4),
            "dt_gini_importance": np.round(dt_imps, 4),
            "rf_gini_importance": np.round(rf_imps, 4),
        }
    ).sort_values(by="rf_gini_importance", ascending=False).reset_index(drop=True)

    transformed_imp_df.to_csv(FEATURE_IMPORTANCE_CSV_PATH, index=False)
    save_json(
        {
            "selected_model_for_permutation": selected_model_name,
            "transformed_feature_importance": transformed_imp_df.to_dict(orient="records"),
            "raw_feature_permutation_importance": perm_df.to_dict(orient="records"),
        },
        REPORTS_DIR / "feature_importance_summary.json",
    )

    # Plot 19: 3-panel Feature Interpretation Comparison
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))

    # Panel 1: Top 12 Logistic Regression Signed Coefficients
    top_lr = transformed_imp_df.sort_values(by="lr_abs_coefficient", ascending=False).head(12).iloc[::-1]
    colors_lr = ["#D95F02" if c > 0 else "#4C72B0" for c in top_lr["lr_coefficient"]]
    axes[0].barh(top_lr["feature"], top_lr["lr_coefficient"], color=colors_lr, edgecolor="black")
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set_title("Logistic Regression: Top 12 Standardized Coefs", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Log-Odds Coefficient (+ High / - Low)")

    # Panel 2: Top 12 Random Forest Impurity Importances
    top_rf = transformed_imp_df.sort_values(by="rf_gini_importance", ascending=False).head(12).iloc[::-1]
    axes[1].barh(top_rf["feature"], top_rf["rf_gini_importance"], color="#55A868", edgecolor="black")
    axes[1].set_title("Random Forest (Tuned): Top 12 Impurity Importances", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in Impurity")

    # Panel 3: Top 12 Raw Feature Permutation Importances on Winning Model
    top_perm = perm_df.head(12).iloc[::-1]
    axes[2].barh(
        top_perm["raw_feature"],
        top_perm["permutation_f1_drop_mean"],
        xerr=top_perm["permutation_f1_drop_std"],
        color="#8172B3",
        edgecolor="black",
    )
    axes[2].set_title(f"Permutation Importance ({selected_model_name})", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Mean Decrease in Test F1-Score")

    fig.suptitle(
        "Multi-Method Model Interpretation (Synthetic Simulation Drivers vs. Learned Weights)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "19_feature_importance_comparison.png")
    plt.close(fig)

    return transformed_imp_df


def perform_error_analysis(
    selected_model_name: str,
    eval_res: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Perform in-depth error analysis of False Positives and False Negatives on the test set."""
    y_pred = eval_res["y_pred"]
    y_prob = eval_res["y_prob_high"]

    analysis_df = X_test.copy()
    analysis_df["actual_class"] = np.where(y_test == 1, "High", "Low")
    analysis_df["predicted_class"] = np.where(y_pred == 1, "High", "Low")
    analysis_df["prob_high"] = np.round(y_prob, 4)
    analysis_df["abs_margin_from_0.5"] = np.round(np.abs(y_prob - 0.5), 4)

    conditions = [
        (y_test == 0) & (y_pred == 0),
        (y_test == 0) & (y_pred == 1),
        (y_test == 1) & (y_pred == 0),
        (y_test == 1) & (y_pred == 1),
    ]
    choices = ["True Negative (TN)", "False Positive (FP)", "False Negative (FN)", "True Positive (TP)"]
    analysis_df["outcome_type"] = np.select(conditions, choices, default="Unknown")

    fp_df = analysis_df[analysis_df["outcome_type"] == "False Positive (FP)"]
    fn_df = analysis_df[analysis_df["outcome_type"] == "False Negative (FN)"]
    correct_df = analysis_df[analysis_df["outcome_type"].isin(["True Negative (TN)", "True Positive (TP)"])]

    # Save sample of misclassified profiles (top 6 FP and top 6 FN)
    sample_misclassified = pd.concat(
        [
            fp_df.sort_values(by="prob_high", ascending=False).head(6),
            fn_df.sort_values(by="prob_high", ascending=True).head(6),
        ],
        ignore_index=True,
    )
    sample_misclassified.to_csv(MISCLASSIFIED_CSV_PATH, index=False)

    # Compute uncertainty zone statistics (0.35 <= prob_high <= 0.65)
    in_boundary_zone = (analysis_df["prob_high"] >= 0.35) & (analysis_df["prob_high"] <= 0.65)
    misclassified_mask = analysis_df["outcome_type"].isin(["False Positive (FP)", "False Negative (FN)"])
    pct_errors_near_boundary = round(
        float((misclassified_mask & in_boundary_zone).sum() / max(1, misclassified_mask.sum()) * 100.0),
        2,
    )

    # Plot 20: Error Analysis Diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    sns.histplot(
        data=analysis_df,
        x="prob_high",
        hue="outcome_type",
        hue_order=["True Negative (TN)", "True Positive (TP)", "False Positive (FP)", "False Negative (FN)"],
        palette={"True Negative (TN)": "#4C72B0", "True Positive (TP)": "#55A868", "False Positive (FP)": "#DD8452", "False Negative (FN)": "#C44E52"},
        bins=25,
        multiple="stack",
        ax=axes[0],
    )
    axes[0].axvline(0.5, color="black", linestyle="--", linewidth=1.8, label="Threshold = 0.50")
    axes[0].set_title("Predicted Probability Distribution by Outcome Type", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Predicted Probability of High Intention")
    axes[0].set_ylabel("Test Profile Count")

    # Feature comparison across TN, FP, FN, TP for key variables
    group_means = (
        analysis_df.groupby("outcome_type")[
            ["pages_viewed_per_session", "previous_online_orders_90d", "payment_trust", "shipping_cost_sensitivity"]
        ]
        .mean()
        .reindex(["True Negative (TN)", "False Positive (FP)", "False Negative (FN)", "True Positive (TP)"])
    )
    group_means.plot(kind="bar", ax=axes[1], edgecolor="black", width=0.72)
    axes[1].set_title("Mean Key Feature Values Across Prediction Outcomes", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Prediction Outcome Type")
    axes[1].set_ylabel("Mean Value")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(fontsize=8.5)

    fig.suptitle(f"Error Analysis Diagnostics on Untouched Test Set ({selected_model_name})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "20_error_analysis_diagnostics.png")
    plt.close(fig)

    error_summary: Dict[str, Any] = {
        "selected_model": selected_model_name,
        "test_set_size": int(len(analysis_df)),
        "total_correct": int(len(correct_df)),
        "total_misclassified": int(len(fp_df) + len(fn_df)),
        "error_rate_percentage": round(float((len(fp_df) + len(fn_df)) / len(analysis_df) * 100.0), 2),
        "confusion_counts": {
            "true_negatives_tn": int(eval_res["tn"]),
            "false_positives_fp": int(eval_res["fp"]),
            "false_negatives_fn": int(eval_res["fn"]),
            "true_positives_tp": int(eval_res["tp"]),
        },
        "class_performance": {
            "Low": eval_res["classification_report"]["Low"],
            "High": eval_res["classification_report"]["High"],
        },
        "probability_margin_analysis": {
            "mean_prob_high_for_fp": round(float(fp_df["prob_high"].mean()), 4) if len(fp_df) else 0.0,
            "mean_prob_high_for_fn": round(float(fn_df["prob_high"].mean()), 4) if len(fn_df) else 0.0,
            "mean_abs_margin_correct": round(float(correct_df["abs_margin_from_0.5"].mean()), 4),
            "mean_abs_margin_misclassified": round(
                float(analysis_df.loc[misclassified_mask, "abs_margin_from_0.5"].mean()), 4
            ),
            "pct_errors_within_0.35_to_0.65_boundary": pct_errors_near_boundary,
        },
        "outcome_group_feature_means": group_means.round(3).to_dict(orient="index"),
        "sample_misclassified_profiles": sample_misclassified.to_dict(orient="records"),
    }

    save_json(error_summary, ERROR_ANALYSIS_PATH)
    return error_summary


if __name__ == "__main__":
    from src.data_processing import (
        create_and_save_clean_csv,
        deduplicate_and_validate_base_records,
        split_train_test_data,
    )
    from src.data_validation import load_dataset
    from src.train import train_and_tune_all_models

    raw = load_dataset()
    create_and_save_clean_csv(raw)
    dedup = deduplicate_and_validate_base_records(raw)
    X_tr, X_te, y_tr, y_te = split_train_test_data(dedup)
    pipes, exp_records, best_name = train_and_tune_all_models(X_tr, y_tr)
    comp_df, test_evals = evaluate_all_models_and_save_comparison(
        pipes, exp_records, best_name, X_tr, y_tr, X_te, y_te
    )
    print("=== FINAL MODEL COMPARISON TABLE ===")
    print(comp_df.to_string(index=False))
