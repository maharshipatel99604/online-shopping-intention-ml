"""Exploratory Data Analysis (EDA) module producing statistical summaries and publication-quality figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr

from src.utils import (
    ATTITUDE_RATING_FEATURES,
    BINARY_FEATURES,
    FIGURES_DIR,
    NOMINAL_CATEGORIES_MAP,
    NOMINAL_CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    ORDINAL_CATEGORIES_MAP,
    ORDINAL_CATEGORICAL_FEATURES,
    REPORTS_DIR,
    TARGET_COL,
    ensure_directories,
    save_json,
)

EDA_SUMMARY_PATH: Path = REPORTS_DIR / "eda_summary_stats.json"

# Clean academic styling
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


def compute_cramers_v(x: pd.Series, y: pd.Series) -> Dict[str, float]:
    """Compute Chi-Square statistic, p-value, and bias-corrected Cramer's V for two categorical series."""
    ct = pd.crosstab(x, y)
    chi2, p_val, dof, _ = chi2_contingency(ct)
    n = ct.sum().sum()
    phi2 = chi2 / max(1, n)
    r, k = ct.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1, (n - 1)))
    rcorr = r - ((r - 1) ** 2) / max(1, (n - 1))
    kcorr = k - ((k - 1) ** 2) / max(1, (n - 1))
    denom = min((kcorr - 1), (rcorr - 1))
    cramers_v = float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0
    return {
        "chi2": round(float(chi2), 3),
        "p_value": float(p_val),
        "dof": int(dof),
        "cramers_v": round(cramers_v, 4),
    }


def generate_all_eda_figures_and_stats(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    figures_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate all 15 EDA plots and compute exact statistical summaries."""
    ensure_directories()
    out_dir = figures_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_summary: Dict[str, Any] = {}

    # 1. Target class distribution (Plot 01)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    target_counts = clean_df[TARGET_COL].value_counts().reindex(["Low", "High"])
    target_pcts = (target_counts / len(clean_df) * 100.0).round(2)
    bars = ax.bar(
        target_counts.index,
        target_counts.values,
        color=["#4C72B0", "#DD8452"],
        edgecolor="black",
        width=0.52,
    )
    for bar, count, pct in zip(bars, target_counts.values, target_pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 45,
            f"{count:,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Target Class Distribution (Purchase Intention)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Purchase Intention Class")
    ax.set_ylabel("Number of Synthetic Profiles")
    ax.set_ylim(0, max(target_counts.values) * 1.16)
    fig.savefig(out_dir / "01_target_distribution.png")
    plt.close(fig)

    stats_summary["target_distribution"] = {
        "counts": {k: int(v) for k, v in target_counts.to_dict().items()},
        "percentages": {k: float(v) for k, v in target_pcts.to_dict().items()},
    }

    # 2. Numerical feature histograms (Plot 02)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    for idx, col in enumerate(NUMERICAL_FEATURES):
        ax = axes_flat[idx]
        sns.histplot(clean_df[col], kde=True, ax=ax, color="#2B5C8F", bins=28)
        mean_v = clean_df[col].mean()
        med_v = clean_df[col].median()
        ax.axvline(mean_v, color="#D95F02", linestyle="--", linewidth=1.5, label=f"Mean: {mean_v:.1f}")
        ax.axvline(med_v, color="#1B9E77", linestyle="-", linewidth=1.5, label=f"Median: {med_v:.1f}")
        ax.set_title(col.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
    for unused_ax in axes_flat[len(NUMERICAL_FEATURES):]:
        unused_ax.axis("off")
    fig.suptitle("Distributions of Numerical Customer, Browsing & Discount Features", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "02_numerical_histograms.png")
    plt.close(fig)

    # 3. Box plots for numerical variables (Plot 03)
    n_num = len(NUMERICAL_FEATURES)
    fig, axes = plt.subplots(1, n_num, figsize=(3.0 * n_num, 4.5))
    for idx, col in enumerate(NUMERICAL_FEATURES):
        sns.boxplot(
            data=clean_df,
            x=TARGET_COL,
            y=col,
            hue=TARGET_COL,
            order=["Low", "High"],
            palette=["#4C72B0", "#DD8452"],
            legend=False,
            ax=axes[idx],
        )
        axes[idx].set_title(col.replace("_", " ").title(), fontsize=9, fontweight="bold")
        axes[idx].set_xlabel("Purchase Intention")
    fig.suptitle("Box Plots of Numerical Features by Purchase Intention", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "03_numerical_boxplots.png")
    plt.close(fig)

    # 4. Category-frequency bar charts (Plot 04)
    cat_overview_cols = [
        "region_type",
        "preferred_device",
        "preferred_product_category",
        "shopping_frequency",
        "monthly_spending_band",
        "cart_abandonment_frequency",
        "sale_event_type",
        "product_novelty",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12.5))
    axes_cat = axes.flatten()
    for idx, col in enumerate(cat_overview_cols):
        ax = axes_cat[idx]
        if col in ORDINAL_CATEGORIES_MAP:
            order = ORDINAL_CATEGORIES_MAP[col]
        elif col in NOMINAL_CATEGORIES_MAP and col in ("sale_event_type", "product_novelty"):
            order = NOMINAL_CATEGORIES_MAP[col]
        else:
            order = clean_df[col].value_counts().index.tolist()
        counts = clean_df[col].value_counts().reindex(order)
        sns.barplot(
            x=counts.values,
            y=counts.index,
            hue=counts.index,
            palette="Blues_r",
            legend=False,
            ax=ax,
        )
        ax.set_title(col.replace("_", " ").title(), fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Count")
        ax.set_ylabel("")
    for unused_ax in axes_cat[len(cat_overview_cols):]:
        unused_ax.axis("off")
    fig.suptitle("Categorical and Ordinal Feature Frequencies", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "04_categorical_frequencies.png")
    plt.close(fig)

    # Helper function for bivariate stacked percentage / High-intention rate charts
    def _plot_intention_rate_by_category(
        col: str,
        filename: str,
        title: str,
        order: Optional[List[Any]] = None,
    ) -> Dict[str, float]:
        ct_pct = (
            pd.crosstab(clean_df[col], clean_df[TARGET_COL], normalize="index") * 100.0
        )
        if order is not None:
            ct_pct = ct_pct.reindex(order)
        else:
            ct_pct = ct_pct.sort_values(by="High", ascending=False)

        fig_local, ax_local = plt.subplots(figsize=(7.5, 4.5))
        ct_pct[["Low", "High"]].plot(
            kind="bar",
            stacked=True,
            color=["#4C72B0", "#DD8452"],
            edgecolor="black",
            ax=ax_local,
            width=0.62,
        )
        for idx_bar, high_val in enumerate(ct_pct["High"].values):
            ax_local.text(
                idx_bar,
                100 - high_val / 2.0,
                f"{high_val:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=9,
            )
        ax_local.set_title(title, fontsize=11.5, fontweight="bold")
        ax_local.set_xlabel(col.replace("_", " ").title())
        ax_local.set_ylabel("Percentage of Profiles (%)")
        ax_local.set_ylim(0, 108)
        ax_local.legend(title="Intention", loc="upper right")
        plt.xticks(rotation=25, ha="right")
        fig_local.tight_layout()
        fig_local.savefig(out_dir / filename)
        plt.close(fig_local)
        return {str(k): round(float(v), 2) for k, v in ct_pct["High"].to_dict().items()}

    # 5. Shopping frequency vs purchase intention (Plot 05)
    stats_summary["high_rate_by_shopping_frequency"] = _plot_intention_rate_by_category(
        "shopping_frequency",
        "05_shopping_frequency_vs_intention.png",
        "Shopping Frequency vs. Purchase Intention Rate",
        order=ORDINAL_CATEGORIES_MAP["shopping_frequency"],
    )

    # 6. Product category vs purchase intention (Plot 06)
    stats_summary["high_rate_by_product_category"] = _plot_intention_rate_by_category(
        "preferred_product_category",
        "06_product_category_vs_intention.png",
        "Preferred Product Category vs. Purchase Intention Rate",
    )

    # 7. Device type vs purchase intention (Plot 07)
    stats_summary["high_rate_by_device"] = _plot_intention_rate_by_category(
        "preferred_device",
        "07_device_vs_intention.png",
        "Preferred Device Type vs. Purchase Intention Rate",
        order=["Desktop", "Tablet", "Mobile"],
    )

    # 8. Discount sensitivity vs purchase intention (Plot 08)
    stats_summary["high_rate_by_discount_sensitivity"] = _plot_intention_rate_by_category(
        "discount_sensitivity",
        "08_discount_sensitivity_vs_intention.png",
        "Discount Sensitivity Rating (1-5) vs. Purchase Intention Rate",
        order=[1, 2, 3, 4, 5],
    )

    # 9. Review influence vs purchase intention (Plot 09)
    stats_summary["high_rate_by_review_influence"] = _plot_intention_rate_by_category(
        "review_influence",
        "09_review_influence_vs_intention.png",
        "Customer Review Influence (1-5) vs. Purchase Intention Rate",
        order=[1, 2, 3, 4, 5],
    )

    # 10. Payment trust vs purchase intention (Plot 10)
    stats_summary["high_rate_by_payment_trust"] = _plot_intention_rate_by_category(
        "payment_trust",
        "10_payment_trust_vs_intention.png",
        "Payment Security Trust (1-5) vs. Purchase Intention Rate",
        order=[1, 2, 3, 4, 5],
    )

    # 21. Sale event type vs purchase intention (Plot 21): shopping-context column
    stats_summary["high_rate_by_sale_event"] = _plot_intention_rate_by_category(
        "sale_event_type",
        "21_sale_event_vs_intention.png",
        "Sale Event During Session vs. Purchase Intention Rate",
        order=NOMINAL_CATEGORIES_MAP["sale_event_type"],
    )

    # 22. Product novelty vs purchase intention (Plot 22)
    stats_summary["high_rate_by_product_novelty"] = _plot_intention_rate_by_category(
        "product_novelty",
        "22_product_novelty_vs_intention.png",
        "Product Novelty (New / Regular / Clearance) vs. Purchase Intention Rate",
        order=NOMINAL_CATEGORIES_MAP["product_novelty"],
    )

    # 23. Discount band vs purchase intention (Plot 23). The band is a derived,
    # analysis-only column (the model uses the raw discount_percent_offered).
    discount_bins = [-1, 0, 15, 30, 45, 70]
    discount_labels = ["0% (no sale)", "1-15%", "16-30%", "31-45%", "46-70%"]
    clean_df = clean_df.copy()
    clean_df["discount_band"] = pd.cut(
        clean_df["discount_percent_offered"], bins=discount_bins, labels=discount_labels
    ).astype(str)
    stats_summary["high_rate_by_discount_band"] = _plot_intention_rate_by_category(
        "discount_band",
        "23_discount_band_vs_intention.png",
        "Discount Offered (%) vs. Purchase Intention Rate",
        order=discount_labels,
    )
    stats_summary["profiles_by_discount_band"] = {
        str(k): int(v)
        for k, v in clean_df["discount_band"].value_counts().reindex(discount_labels).items()
    }
    clean_df = clean_df.drop(columns=["discount_band"])

    # 11. Delivery reliability and return-policy confidence analysis (Plot 11)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for idx, col in enumerate(["delivery_reliability_importance", "return_policy_confidence"]):
        ct = pd.crosstab(clean_df[col], clean_df[TARGET_COL], normalize="index") * 100.0
        ct = ct.reindex([1, 2, 3, 4, 5])
        ct[["Low", "High"]].plot(
            kind="bar",
            stacked=True,
            color=["#4C72B0", "#DD8452"],
            edgecolor="black",
            ax=axes[idx],
        )
        axes[idx].set_title(
            f"{col.replace('_', ' ').title()} vs. Intention", fontsize=11, fontweight="bold"
        )
        axes[idx].set_xlabel("Rating (1 = Lowest, 5 = Highest)")
        axes[idx].set_ylabel("Percentage (%)")
        axes[idx].tick_params(axis="x", rotation=0)
    fig.suptitle(
        "Delivery Reliability Importance & Return-Policy Confidence Analysis",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "11_delivery_and_return_confidence.png")
    plt.close(fig)

    stats_summary["high_rate_by_return_policy_confidence"] = {
        str(k): round(float(v), 2)
        for k, v in (
            pd.crosstab(
                clean_df["return_policy_confidence"],
                clean_df[TARGET_COL],
                normalize="index",
            )["High"]
            * 100.0
        )
        .to_dict()
        .items()
    }

    # 12. Appropriate correlation analysis (Plot 12)
    # Use Pearson for continuous/count variables and Spearman rank correlation for ordinal attitude ratings + binary target
    df_corr = clean_df[NUMERICAL_FEATURES + ATTITUDE_RATING_FEATURES].copy()
    df_corr["target_high_binary"] = (clean_df[TARGET_COL] == "High").astype(int)
    spearman_corr = df_corr.corr(method="spearman")
    pearson_num_corr = clean_df[NUMERICAL_FEATURES].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(12, 9.5))
    sns.heatmap(
        spearman_corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-0.6,
        vmax=0.8,
        linewidths=0.5,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title(
        "Spearman Rank Correlation Matrix (Numerical, Attitude Ratings & Target)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "12_correlation_heatmap.png")
    plt.close(fig)

    target_corrs = (
        spearman_corr["target_high_binary"]
        .drop("target_high_binary")
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )
    stats_summary["spearman_correlation_with_target"] = {
        str(k): float(v) for k, v in target_corrs.items()
    }
    stats_summary["pearson_numerical_correlations"] = {
        "pages_vs_session_duration": round(
            float(
                pearson_num_corr.loc[
                    "pages_viewed_per_session", "average_session_duration_seconds"
                ]
            ),
            4,
        ),
        "sessions_vs_previous_orders": round(
            float(
                pearson_num_corr.loc[
                    "sessions_last_30_days", "previous_online_orders_90d"
                ]
            ),
            4,
        ),
    }

    # 13. Categorical association analysis (Cramer's V with Target) (Plot 13)
    cat_and_ord_cols = (
        ORDINAL_CATEGORICAL_FEATURES + NOMINAL_CATEGORICAL_FEATURES + BINARY_FEATURES
    )
    cramers_records = []
    for col in cat_and_ord_cols:
        res = compute_cramers_v(clean_df[col], clean_df[TARGET_COL])
        cramers_records.append({"feature": col, **res})
    cramers_df = pd.DataFrame(cramers_records).sort_values(
        by="cramers_v", ascending=False
    )

    fig, ax = plt.subplots(figsize=(9, 5.6))
    sns.barplot(
        data=cramers_df,
        x="cramers_v",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    for idx, row in enumerate(cramers_df.itertuples()):
        ax.text(
            row.cramers_v + 0.005,
            idx,
            f"V = {row.cramers_v:.3f} (p={row.p_value:.1e})",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, max(cramers_df["cramers_v"]) * 1.28)
    ax.set_title(
        "Categorical & Ordinal Associations with Purchase Intention (Cramér's V)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Bias-Corrected Cramér's V")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(out_dir / "13_categorical_associations_cramers_v.png")
    plt.close(fig)

    stats_summary["categorical_associations"] = cramers_df.to_dict(orient="records")

    # 14. Feature-distribution comparisons across target classes (Plot 14)
    key_comp_cols = [
        "pages_viewed_per_session",
        "previous_online_orders_90d",
        "average_session_duration_seconds",
        "sessions_last_30_days",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    mann_whitney_results: Dict[str, Any] = {}
    for idx, col in enumerate(key_comp_cols):
        ax = axes.flatten()[idx]
        sns.kdeplot(
            data=clean_df,
            x=col,
            hue=TARGET_COL,
            hue_order=["Low", "High"],
            fill=True,
            common_norm=False,
            palette=["#4C72B0", "#DD8452"],
            alpha=0.4,
            ax=ax,
        )
        low_vals = clean_df.loc[clean_df[TARGET_COL] == "Low", col]
        high_vals = clean_df.loc[clean_df[TARGET_COL] == "High", col]
        u_stat, p_val = mannwhitneyu(high_vals, low_vals, alternative="two-sided")
        mann_whitney_results[col] = {
            "low_median": round(float(low_vals.median()), 2),
            "high_median": round(float(high_vals.median()), 2),
            "low_mean": round(float(low_vals.mean()), 2),
            "high_mean": round(float(high_vals.mean()), 2),
            "mann_whitney_p": float(p_val),
        }
        ax.set_title(
            f"{col.replace('_', ' ').title()} (Low Med={low_vals.median():.1f}, High Med={high_vals.median():.1f})",
            fontsize=10,
            fontweight="bold",
        )
    fig.suptitle(
        "Kernel Density Comparison of Key Behavioral Features Across Target Classes",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "14_feature_distributions_by_target.png")
    plt.close(fig)

    # Also record the class-wise statistics for every remaining numerical feature
    # (age, discount_percent_offered, ...) so reports only quote computed values.
    for col in NUMERICAL_FEATURES:
        if col in mann_whitney_results:
            continue
        low_vals = clean_df.loc[clean_df[TARGET_COL] == "Low", col]
        high_vals = clean_df.loc[clean_df[TARGET_COL] == "High", col]
        _, p_val = mannwhitneyu(high_vals, low_vals, alternative="two-sided")
        mann_whitney_results[col] = {
            "low_median": round(float(low_vals.median()), 2),
            "high_median": round(float(high_vals.median()), 2),
            "low_mean": round(float(low_vals.mean()), 2),
            "high_mean": round(float(high_vals.mean()), 2),
            "mann_whitney_p": float(p_val),
        }

    stats_summary["numerical_by_target_mann_whitney"] = mann_whitney_results

    # 15. Missing-value and duplicate visualizations on raw data (Plot 15)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    miss_counts = raw_df.isna().sum()
    miss_NonZero = miss_counts[miss_counts > 0].sort_values(ascending=True)
    axes[0].barh(miss_NonZero.index, miss_NonZero.values, color="#C44E52", edgecolor="black")
    for idx, val in enumerate(miss_NonZero.values):
        axes[0].text(val + 1.2, idx, f"{val} ({val/len(raw_df)*100:.2f}%)", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(miss_NonZero.values) * 1.25)
    axes[0].set_title("Injected Missing Values in Raw Dataset (by Feature)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Missing Value Count")

    dup_count = int(raw_df.duplicated(keep="first").sum())
    unique_count = len(raw_df) - dup_count
    bars = axes[1].bar(
        ["Unique Base Records", "Exact Duplicate Copies"],
        [unique_count, dup_count],
        color=["#55A868", "#CCB974"],
        edgecolor="black",
        width=0.5,
    )
    for bar, count in zip(bars, [unique_count, dup_count]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 80,
            f"{count:,}",
            ha="center",
            fontweight="bold",
        )
    axes[1].set_ylim(0, unique_count * 1.15)
    axes[1].set_title(
        f"Raw Dataset Record Composition ({len(raw_df):,} Total Rows)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_ylabel("Row Count")
    fig.tight_layout()
    fig.savefig(out_dir / "15_missing_and_duplicates_summary.png")
    plt.close(fig)

    save_json(stats_summary, EDA_SUMMARY_PATH)
    return stats_summary


if __name__ == "__main__":
    from src.data_processing import create_and_save_clean_csv
    from src.data_validation import load_dataset

    raw_data = load_dataset()
    clean_data = create_and_save_clean_csv(raw_data)
    summary = generate_all_eda_figures_and_stats(raw_data, clean_data)
    print(f"Generated 18 EDA plots in {FIGURES_DIR} and saved summary stats to {EDA_SUMMARY_PATH}")
