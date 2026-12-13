"""Generate the Final PBL PowerPoint Presentation aligned with `MLE_PBL_Project_Instructions.pdf`
(Course: ECSCI24302 - Machine Learning Essentials), featuring +2 pt enlarged typography and enlarged diagrams.

Outputs:
- `reports/Final_Presentation_MLE_PBL.pptx`
- `reports/Online_Shopping_Intention_Presentation.pptx` (kept synced)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.predict import get_sample_customer_profiles
from src.recommend import (
    classify_shopper_persona,
    compute_intention_pillars,
    explain_prediction,
    recommend_actions,
)
from src.utils import (
    DATA_QUALITY_REPORT_PATH,
    ERROR_ANALYSIS_PATH,
    EXPERIMENT_LOG_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    REPORTS_DIR,
    load_json,
)

FINAL_PPTX_PATH = REPORTS_DIR / "Final_Presentation_MLE_PBL.pptx"
SYNCED_PPTX_PATH = REPORTS_DIR / "Online_Shopping_Intention_Presentation.pptx"
DEMO_PILLAR_FIG_PATH = FIGURES_DIR / "24_demo_five_pillar_profile.png"
DEMO_CONVERSION_FIG_PATH = FIGURES_DIR / "25_demo_conversion_strategy_lift.png"

# Executive Academic Color Palette
DARK_NAVY = RGBColor(15, 23, 42)        # #0F172A
ACCENT_BLUE = RGBColor(37, 99, 235)     # #2563EB
HEADER_BG = RGBColor(30, 58, 138)       # #1E3A8A
SOFT_BG = RGBColor(248, 250, 252)       # #F8FAFC
CARD_BORDER = RGBColor(203, 213, 225)   # #CBD5E1
ROW_ALT_BG = RGBColor(241, 245, 249)    # #F1F5F9
WINNER_ROW_BG = RGBColor(219, 234, 254) # #DBEAFE
TEXT_DARK = RGBColor(30, 41, 59)        # #1E293B
TEXT_MUTED = RGBColor(100, 116, 139)    # #64748B
WHITE = RGBColor(255, 255, 255)
HERO_SUB = RGBColor(191, 219, 254)      # #BFDBFE

TOTAL_SLIDES = 21


def _generate_demo_pillar_figure(pillars: List[Dict[str, Any]], out_path: Path) -> Path:
    """Render a high-DPI 0-10 5-pillar grouped bar chart (+2pt text) for Slide 17."""
    labels = [
        "Browsing\nEngagement",
        "Platform\nTrust & UX",
        "Offer &\nDeal Appeal",
        "Checkout\nReadiness",
        "Habit &\nLoyalty",
    ]
    user_vals = [float(p["score"]) for p in pillars]
    typ_vals = [float(p["typical_score"]) for p in pillars]

    x = np.arange(len(labels))
    bar_w = 0.36

    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=190)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    ax.grid(axis="y", color="#CBD5E1", linestyle="--", linewidth=0.9, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    b_user = ax.bar(
        x - bar_w / 2,
        user_vals,
        width=bar_w,
        color="#2563EB",
        edgecolor="#1D4ED8",
        linewidth=0.9,
        label="Demo Shopper",
        zorder=3,
    )
    b_typ = ax.bar(
        x + bar_w / 2,
        typ_vals,
        width=bar_w,
        color="#94A3B8",
        edgecolor="#64748B",
        linewidth=0.9,
        label="Typical Shopper",
        zorder=3,
    )

    for b in b_user:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 0.18,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1E3A8A",
        )
    for b in b_typ:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 0.18,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=10.0,
            color="#475569",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, color="#0F172A", fontweight="bold")
    ax.set_ylim(0, 11.6)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Intention Score (0–10 Scale)", fontsize=11, color="#0F172A", fontweight="bold")
    ax.set_title(
        "5-Pillar Behavioural Intention Profile (0–10 Scale)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=10.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=190)
    plt.close(fig)
    return out_path


def _generate_demo_conversion_lift_figure(plan_report: Dict[str, Any], out_path: Path) -> Path:
    """Render a high-DPI 3-step Greedy Conversion Lift staircase chart (+2pt text) for Slide 19."""
    short_lever_labels = {
        "show_promotion": "Session Promo",
        "wishlist_nudge": "Wishlist Nudge",
        "free_shipping": "Free Shipping",
        "easy_returns": "Easy Returns",
        "trust_badges": "Trust Badges",
        "simplify_checkout": "1-Click UX",
        "more_payment_options": "UPI/COD/EMI",
        "cart_recovery": "Cart Recovery",
        "start_discount": "15% Discount",
        "flash_sale": "Flash Sale",
        "deeper_discount": "+10% Discount",
        "feature_new_arrival": "New Arrival",
    }

    base_pct = float(plan_report["baseline_probability_percent"])
    labels = ["Baseline\nProfile"]
    values = [base_pct]
    gains = [0.0]

    for s in plan_report["combined_plan"]:
        short_lbl = short_lever_labels.get(str(s["id"]), str(s["id"]))
        labels.append(f"Step {s['step']}\n{short_lbl}")
        values.append(float(s["probability_after_step_percent"]))
        gains.append(float(s["step_gain_pp"]))

    colors = [
        "#64748B" if idx == 0 else ("#16A34A" if v >= 50.0 else "#2563EB")
        for idx, v in enumerate(values)
    ]
    edges = [
        "#475569" if idx == 0 else ("#15803D" if v >= 50.0 else "#1D4ED8")
        for idx, v in enumerate(values)
    ]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.28), dpi=190)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    ax.grid(axis="y", color="#CBD5E1", linestyle="--", linewidth=0.9, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    bars = ax.bar(x, values, width=0.52, color=colors, edgecolor=edges, linewidth=1.0, zorder=3)
    ax.axhline(
        50.0,
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        zorder=4,
        label="50% Buying Threshold",
    )

    for idx, (b, val, g) in enumerate(zip(bars, values, gains)):
        annot = f"{val:.1f}%" if idx == 0 else f"{val:.1f}%\n(+{g:.1f} pp)"
        ax.text(
            b.get_x() + b.get_width() / 2,
            val + 1.4,
            annot,
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#15803D" if (idx > 0 and val >= 50.0) else "#0F172A",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, color="#0F172A", fontweight="bold")
    y_top = max(66.0, max(values) + 16.0)
    ax.set_ylim(0, y_top)
    ax.tick_params(axis="y", labelsize=9.8)
    ax.set_ylabel("Buying Chance P(High) %", fontsize=10.5, color="#0F172A", fontweight="bold")
    ax.set_title(
        f"Greedy 3-Step Conversion Lift ({base_pct:.1f}% → {values[-1]:.1f}%, +{plan_report['total_gain_pp']:.1f} pp)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")

    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=190)
    plt.close(fig)
    return out_path


def _add_slide_chrome(
    slide,
    slide_num: int,
    section_tag: str,
    title_text: str,
    subtitle_text: Optional[str] = None,
) -> None:
    """Add consistent top accent strip, section tag, title, divider line, and slide footer (+2pt)."""
    top_bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06)
    )
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = ACCENT_BLUE
    top_bar.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(0.35), Inches(0.10), Inches(12.63), Inches(0.98))
    tf = title_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p_tag = tf.paragraphs[0]
    p_tag.text = section_tag.upper()
    p_tag.font.size = Pt(11.5)
    p_tag.font.bold = True
    p_tag.font.color.rgb = ACCENT_BLUE
    p_tag.space_after = Pt(1)

    p_title = tf.add_paragraph()
    p_title.text = title_text
    p_title.font.size = Pt(23)
    p_title.font.bold = True
    p_title.font.color.rgb = DARK_NAVY
    p_title.space_after = Pt(1)

    if subtitle_text:
        p_sub = tf.add_paragraph()
        p_sub.text = subtitle_text
        p_sub.font.size = Pt(13)
        p_sub.font.color.rgb = TEXT_MUTED

    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.35), Inches(1.11), Inches(12.63), Inches(0.015)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = CARD_BORDER
    rule.line.fill.background()

    foot_left = slide.shapes.add_textbox(Inches(0.35), Inches(7.13), Inches(10.0), Inches(0.30))
    fl_p = foot_left.text_frame.paragraphs[0]
    fl_p.text = "ECSCI24302 – Machine Learning Essentials  |  Project-Based Learning (PBL) Final Presentation"
    fl_p.font.size = Pt(11)
    fl_p.font.color.rgb = TEXT_MUTED

    foot_right = slide.shapes.add_textbox(Inches(10.6), Inches(7.13), Inches(2.38), Inches(0.30))
    fr_p = foot_right.text_frame.paragraphs[0]
    fr_p.alignment = PP_ALIGN.RIGHT
    fr_p.text = f"Slide {slide_num} / {TOTAL_SLIDES}"
    fr_p.font.size = Pt(11)
    fr_p.font.bold = True
    fr_p.font.color.rgb = TEXT_MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: Optional[str] = None,
    bullets: Optional[Sequence[str]] = None,
    font_size: float = 14,
    bg_color: RGBColor = SOFT_BG,
    border_color: RGBColor = CARD_BORDER,
) -> Any:
    """Draw a clean rounded-rectangle content card with optional heading and bullet list."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1)

    if title or bullets:
        box = slide.shapes.add_textbox(
            Inches(left + 0.14),
            Inches(top + 0.09),
            Inches(width - 0.28),
            Inches(height - 0.18),
        )
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

        first_para = True
        if title:
            p_t = tf.paragraphs[0]
            first_para = False
            p_t.text = title
            p_t.font.size = Pt(font_size + 1.5)
            p_t.font.bold = True
            p_t.font.color.rgb = HEADER_BG
            p_t.space_after = Pt(3)

        if bullets:
            for line in bullets:
                p = tf.paragraphs[0] if first_para else tf.add_paragraph()
                first_para = False
                is_sub = line.startswith("  - ") or line.startswith("    ")
                clean_text = line.lstrip(" -")
                p.text = ("• " if not is_sub else "    – ") + clean_text
                p.font.size = Pt(font_size - 1 if is_sub else font_size)
                p.font.color.rgb = TEXT_DARK
                p.space_after = Pt(2.5)
    return card


def _add_fitted_image(
    slide,
    fig_name_or_path: str | Path,
    box_left: float,
    box_top: float,
    box_width: float,
    box_height: float,
) -> None:
    """Fit an image inside (box_left, box_top, box_width, box_height) preserving aspect ratio."""
    fig_path = (
        Path(fig_name_or_path)
        if Path(fig_name_or_path).is_absolute() or Path(fig_name_or_path).exists()
        else FIGURES_DIR / str(fig_name_or_path)
    )
    if not fig_path.exists():
        return

    with Image.open(fig_path) as im:
        px_w, px_h = im.size

    scale = min(box_width / float(px_w), box_height / float(px_h))
    disp_w = float(px_w) * scale
    disp_h = float(px_h) * scale
    left = box_left + (box_width - disp_w) / 2.0
    top = box_top + (box_height - disp_h) / 2.0
    slide.shapes.add_picture(
        str(fig_path),
        Inches(left),
        Inches(top),
        width=Inches(disp_w),
        height=Inches(disp_h),
    )


def _add_table(
    slide,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    left: float,
    top: float,
    width: float,
    height: float,
    font_size: float = 12,
    col_widths: Optional[Sequence[float]] = None,
    highlight_rows: Optional[Sequence[int]] = None,
) -> None:
    """Render a styled table with optional custom column widths and highlighted row indices (0-based)."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table
    highlight_set = set(highlight_rows or [])

    if col_widths and len(col_widths) == n_cols:
        for idx, w in enumerate(col_widths):
            table.columns[idx].width = Inches(w)

    for col_idx, h_text in enumerate(headers):
        cell = table.cell(0, col_idx)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        cell.fill.solid()
        cell.fill.fore_color.rgb = HEADER_BG
        p = cell.text_frame.paragraphs[0]
        p.text = str(h_text)
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row_vals in enumerate(rows, start=1):
        is_highlight = (r_idx - 1) in highlight_set
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.fill.solid()
            if is_highlight:
                cell.fill.fore_color.rgb = WINNER_ROW_BG
            elif r_idx % 2 == 0:
                cell.fill.fore_color.rgb = ROW_ALT_BG
            else:
                cell.fill.fore_color.rgb = WHITE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.bold = is_highlight and c_idx == 0
            p.font.color.rgb = DARK_NAVY if is_highlight else TEXT_DARK


def build_presentation(output_path: Path = FINAL_PPTX_PATH) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    dq = load_json(DATA_QUALITY_REPORT_PATH)
    meta = load_json(MODEL_METADATA_PATH)
    err_data = load_json(ERROR_ANALYSIS_PATH)
    comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
    exp_df = pd.read_csv(EXPERIMENT_LOG_PATH)
    imp_json = load_json(REPORTS_DIR / "feature_importance_summary.json")

    # Live demo case study computations for Slides 19–20
    demo_name = "Undecided Mid-Funnel Shopper"
    demo_profile = get_sample_customer_profiles()[demo_name]
    demo_exp = explain_prediction(demo_profile)
    demo_plan = recommend_actions(demo_profile)
    demo_pillars = compute_intention_pillars(demo_profile)
    demo_persona = classify_shopper_persona(demo_profile, demo_pillars)
    _generate_demo_pillar_figure(demo_pillars["pillars"], DEMO_PILLAR_FIG_PATH)
    _generate_demo_conversion_lift_figure(demo_plan, DEMO_CONVERSION_FIG_PATH)

    # ==================================================================
    # Slide 1: Title Slide (+2pt typography)
    # ==================================================================
    s1 = prs.slides.add_slide(blank_layout)
    hero = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(4.55)
    )
    hero.fill.solid()
    hero.fill.fore_color.rgb = DARK_NAVY
    hero.line.fill.background()

    accent_strip = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.55), Inches(13.333), Inches(0.10)
    )
    accent_strip.fill.solid()
    accent_strip.fill.fore_color.rgb = ACCENT_BLUE
    accent_strip.line.fill.background()

    tbox = s1.shapes.add_textbox(Inches(0.55), Inches(0.45), Inches(12.23), Inches(3.95))
    tf1 = tbox.text_frame
    tf1.word_wrap = True

    p_course = tf1.paragraphs[0]
    p_course.text = "COURSE: ECSCI24302 – MACHINE LEARNING ESSENTIALS  |  PROJECT-BASED LEARNING (PBL)"
    p_course.font.size = Pt(14)
    p_course.font.bold = True
    p_course.font.color.rgb = HERO_SUB
    p_course.space_after = Pt(10)

    p_main = tf1.add_paragraph()
    p_main.text = (
        "Online Shopping Purchase Intention Prediction &\n"
        "Customer Behaviour Analysis Using Machine Learning"
    )
    p_main.font.size = Pt(33)
    p_main.font.bold = True
    p_main.font.color.rgb = WHITE
    p_main.space_after = Pt(10)

    p_sub1 = tf1.add_paragraph()
    p_sub1.text = (
        "End-to-End Machine Learning Project: From Data Exploration & Leakage-Free Preprocessing "
        "to Model Evaluation, 5-Pillar Profiles, Shopper Personas & Conversion Strategy"
    )
    p_sub1.font.size = Pt(16)
    p_sub1.font.color.rgb = HERO_SUB

    _add_card(
        s1,
        left=0.45,
        top=4.80,
        width=12.43,
        height=1.02,
        title="Project Team & Submission Details (Final Evaluation & Demonstration)",
        bullets=[
            "Team Members (2–3 Students):  [Member 1 – Enrollment No.]  |  [Member 2 – Enrollment No.]  |  [Member 3 – Enrollment No.]"
        ],
        font_size=13,
    )

    kpis: List[Tuple[str, str]] = [
        ("11,000 Profiles", "10,000 Train / 1,000 Test (27 Cols)"),
        ("25 Raw + 5 Engineered", "40 Pipeline Features | ₹ Spend Tiers"),
        ("Baseline + 3 ML Models", "7 Configs | 5-Fold Stratified CV"),
        ("0.7727 Test F1-Score", "76.70% Test Accuracy | Live Web Analyzer"),
    ]
    for idx, (k_head, k_sub) in enumerate(kpis):
        c_left = 0.45 + idx * 3.15
        _add_card(
            s1,
            left=c_left,
            top=5.96,
            width=2.98,
            height=1.24,
            title=k_head,
            bullets=[k_sub],
            font_size=12,
        )

    # ==================================================================
    # Slide 2: Problem Statement, Motivation & End-to-End ML Workflow
    # ==================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s2,
        slide_num=2,
        section_tag="Section 1 • Problem & Motivation (PBL Stage 1)",
        title_text="Problem Statement, Motivation & Complete ML Pipeline",
        subtitle_text="Addressing e-commerce conversion drop-off via supervised classification and behavioural analysis",
    )
    _add_card(
        s2,
        left=0.35,
        top=1.18,
        width=6.20,
        height=3.62,
        title="Real-World Problem & Motivation",
        bullets=[
            "High Browsing, Low Conversion: Over half of online sessions abandon due to price sensitivity, shipping fees, or low trust.",
            "Cost of Blanket Discounts: Untargeted promos waste margin on ready buyers without fixing trust/return friction for hesitant shoppers.",
            "ML Formulation: Binary classification predicting Purchase Intention (<50% Low / Not Buying vs. >=50% High / Buying).",
            "Behavioural Analyzer: Adds 0–10 5-Pillar scoring, Shopper Personas, and Top-3 Conversion Actions.",
        ],
        font_size=13,
    )
    _add_card(
        s2,
        left=6.73,
        top=1.18,
        width=6.25,
        height=3.62,
        title="Inputs, Target & Expected Deliverables",
        bullets=[
            "Inputs (25 Features): Demographics (4), ₹ spending & browsing habits (6), active sale/discount/novelty context (3), cart/promo/wishlist flags (3), and 1–5 attitude ratings (9).",
            "Target Output: Binary `purchase_intention` ('Low' = 49.15% vs. 'High' = 50.85%) + calibrated buying probability P(High).",
            "Deliverable: Leakage-free Scikit-learn Pipeline evaluated on 1,000 untouched test rows + Streamlit web analyzer (`app.py`).",
        ],
        font_size=13,
    )
    _add_card(
        s2,
        left=0.35,
        top=4.92,
        width=12.63,
        height=2.12,
        title="Complete 19-Stage Machine Learning Workflow (Section 7 Compliance)",
        bullets=[
            "Stages 1–5 (Data & EDA): Problem Definition -> Dataset Citation -> Schema Study -> Quality & Outlier Audit -> Univariate/Bivariate EDA.",
            "Stages 6–9 (Leakage-Free Prep): Deduplication (11,045 -> 11,000) -> Stratified Split (10k Train / 1k Test) -> Imputation, Encoding, Scaling & 5 Engineered Features.",
            "Stages 10–19 (Modelling & Demo): Dummy Baseline + 3 ML Models (LR, DT, RF) -> 5-Fold GridSearchCV -> Test Evaluation -> Error Analysis -> Live Web Demo.",
        ],
        font_size=13,
    )

    # ==================================================================
    # Slide 3: Dataset Description, Source Citation & 27-Column Schema
    # ==================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s3,
        slide_num=3,
        section_tag="Section 2 • Dataset Acquisition & Understanding (PBL Stages 2–3)",
        title_text="Dataset Source, Academic Disclosure & 27-Column Schema",
        subtitle_text="11,000 unique observations (10,000 Training + 1,000 Testing) | 25 Input Features + 1 ID + 1 Target",
    )
    _add_card(
        s3,
        left=0.35,
        top=1.16,
        width=12.63,
        height=1.34,
        title="Dataset Source, Inspiration & Academic Integrity Disclosure",
        bullets=[
            "Public Repository Reference: Session taxonomy inspired by Sakar et al. (2019), 'UCI Online Shoppers Purchasing Intention Dataset' (UCI ML Repository).",
            "Reproducible Simulation: Generated deterministically (`seed=42`, `11,045` raw -> `11,000` unique profiles) with Indian Rupee (₹) spend bands, 1–5 trust/friction attitudes, and active sale/discount conditions.",
        ],
        font_size=12,
    )
    schema_rows = [
        ["Identifier (1)", "synthetic_customer_id", "String ID", "SYN_CUST_00001..11000; excluded from training"],
        ["Customer Profile (4)", "age, region_type, preferred_device, preferred_product_category", "1 Num, 3 Nom", "18–75 yrs; Metro..Rural; Mobile/Desktop/Tablet; 6 categories"],
        ["Shopping Habits (6)", "shopping_frequency, monthly_spending_band, previous_online_orders_90d, sessions_last_30_days, average_session_duration_seconds, pages_viewed_per_session", "2 Ord, 4 Num", "Rarely..Weekly; ₹ Spend (<₹4k to >₹35k); order/visit/page counts"],
        ["Attitude Ratings (9)", "discount_sensitivity, review_influence, payment_trust, delivery_reliability_importance, return_policy_confidence, shipping_cost_sensitivity, website_usability, payment_options_satisfaction, brand_loyalty", "9 Likert (1–5)", "Integer rating scale (1 = Very Low to 5 = Very High)"],
        ["Behaviour & Prefs (3)", "cart_abandonment_frequency, promotion_seen_in_session, wishlist_usage", "1 Ord, 2 Bin", "Abandonment (Never..Always); Binary flags (No / Yes)"],
        ["Offer Context (3)", "sale_event_type, discount_percent_offered, product_novelty", "2 Nom, 1 Num", "No/Regular/Flash/Festival Sale; 0–70% (0% iff No Sale); Novelty"],
        ["Target Variable (1)", "purchase_intention", "Binary Class", "Low (<50%, 5,406 [49.15%]) vs. High (>=50%, 5,594 [50.85%])"],
    ]
    _add_table(
        s3,
        headers=["Feature Group", "Column Names", "Data Types", "Domain Rules & Scale"],
        rows=schema_rows,
        left=0.35,
        top=2.58,
        width=12.63,
        height=4.44,
        font_size=11.5,
        col_widths=[2.00, 4.75, 1.55, 4.33],
    )

    # ==================================================================
    # Slide 4: Data Quality Check — Enlarged Diagram + +2pt Text
    # ==================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s4,
        slide_num=4,
        section_tag="Section 2 • Data Quality Audit & Outlier Analysis (PBL Stage 4)",
        title_text="Data Quality Check: Missing Values, Duplicates & Outliers",
        subtitle_text=f"Raw: {dq['dimensions']['rows']:,} × 27  |  Exact Duplicates Removed: {dq['duplicates']['exact_duplicate_rows']}  |  Clean Unique Profiles: {dq['duplicates']['unique_customer_ids']:,}",
    )
    miss_rows = [
        [m["column"], str(m["missing_count"]), f"{m['missing_percentage']:.2f}%"]
        for m in dq["missing_values"]["columns_with_missing"]
    ]
    _add_table(
        s4,
        headers=["Column with Missingness", "Count", "Missing %"],
        rows=miss_rows,
        left=0.35,
        top=1.16,
        width=4.95,
        height=3.12,
        font_size=12,
        col_widths=[2.95, 0.95, 1.05],
    )
    # Enlarged diagram box: 7.55 in wide (up from 6.53 in)
    _add_fitted_image(s4, "15_missing_and_duplicates_summary.png", 5.43, 1.16, 7.55, 3.12)

    _add_card(
        s4,
        left=0.35,
        top=4.38,
        width=12.63,
        height=2.66,
        title="Automated Validation & Outlier Retention Summary (`src/data_validation.py`)",
        bullets=[
            f"Missingness & Duplicates: {dq['missing_values']['total_missing_cells']:,} missing cells across 7 input features (0 in ID/target); 45 exact duplicates removed before train-test split.",
            "Domain & Cross-Field Integrity: 0 out-of-range numeric/rating values, 0 invalid categories, and 0 sale-vs-discount inconsistencies (`No Sale` -> `0%`).",
            "Outlier Analysis (1.5 × IQR): Upper-tail counts in session duration (353 rows, max 1,515.5s), pages viewed (319 rows, max 34.7), and 90d orders (146 rows, max 26) reflect genuine power shoppers — retained and stabilized via median imputation + `ln(1 + duration)`.",
        ],
        font_size=12.5,
    )

    # ==================================================================
    # Slide 5: EDA (1/4) — Simple-Word Findings + Enlarged Diagrams
    # ==================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s5,
        slide_num=5,
        section_tag="Section 2 • Exploratory Data Analysis (PBL Stage 5 — Part 1 of 4)",
        title_text="EDA Finding 1: Buyers vs. Non-Buyers & Typical Shopper Profile",
        subtitle_text="What our 11,000 customer profiles look like before training any Machine Learning model",
    )
    # Enlarged diagrams: height increased from 3.82 -> 4.30 in
    _add_fitted_image(s5, "01_target_distribution.png", 0.35, 1.15, 5.45, 4.30)
    _add_fitted_image(s5, "02_numerical_histograms.png", 5.90, 1.15, 7.08, 4.30)
    _add_card(
        s5,
        left=0.35,
        top=5.50,
        width=12.63,
        height=1.56,
        title="What We Found in Simple Words (11,000 Unique Shoppers)",
        bullets=[
            "Almost 50–50 Split: 5,594 shoppers (50.9%) intend to buy (High) and 5,406 (49.1%) do not (Low) — giving a fair, balanced dataset.",
            "Typical Customer: Most shoppers are 35–55 years old (median 44), view ~7 pages, and spend ~4.7 minutes (283s) per visit.",
            "Serious Power Shoppers: A smaller group browses 20–35 pages or 15–25 minutes, so we use median values instead of simple averages.",
        ],
        font_size=12.2,
    )

    # ==================================================================
    # Slide 6: EDA (2/4) — Simple-Word Browsing & Habit Comparison
    # ==================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s6,
        slide_num=6,
        section_tag="Section 2 • Exploratory Data Analysis (PBL Stage 5 — Part 2 of 4)",
        title_text="EDA Finding 2: Active Browsers & Regular Shoppers Buy Much More",
        subtitle_text="Comparing browsing effort, past orders, and shopping frequency between buyers and non-buyers",
    )
    # Enlarged top boxplot strip (height 2.38 -> 2.70, width 12.63 -> 10.87 in wide!) & enlarged bottom diagram
    _add_fitted_image(s6, "03_numerical_boxplots.png", 0.35, 1.14, 12.63, 2.70)
    _add_fitted_image(s6, "05_shopping_frequency_vs_intention.png", 0.35, 3.88, 5.85, 3.18)
    _add_card(
        s6,
        left=6.32,
        top=3.88,
        width=6.66,
        height=3.18,
        title="How Buyers Differ from Non-Buyers (Simple Comparison)",
        bullets=[
            "More Pages Viewed: Buyers check 8.5 pages per visit vs. only 5.6 pages for non-buyers.",
            "Longer Time Spent: Buyers stay ~5.6 mins (336s) per visit vs. 4.0 mins (240s) for non-buyers.",
            "More Past Activity: Buyers visited 15 times in 30 days (vs. 10) and placed 6 past orders (vs. 4).",
            "Better Discounts Seen: Typical buyer saw an 11% discount vs. 0% for a typical non-buyer.",
            "Regular Habit Wins: Only 31.2% of Rare shoppers buy, rising to 44.2% (Monthly), 59.7% (Bi-Weekly), and 73.3% for Weekly shoppers.",
        ],
        font_size=12.3,
    )

    # ==================================================================
    # Slide 7: EDA (3/4) — Simple-Word Sales, Discounts & Product Deals
    # ==================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s7,
        slide_num=7,
        section_tag="Section 2 • Exploratory Data Analysis (PBL Stage 5 — Part 3 of 4)",
        title_text="EDA Finding 3: Sales, Bigger Discounts & Fresh Deals Boost Buying",
        subtitle_text="How live sale events, discount levels, and product type increase a shopper's chance of buying",
    )
    # 2x2 Quadrant Grid makes each of the 3 charts ~5.0 in wide (up from 4.0 in!)
    _add_fitted_image(s7, "21_sale_event_vs_intention.png", 0.35, 1.15, 6.15, 2.92)
    _add_fitted_image(s7, "23_discount_band_vs_intention.png", 6.80, 1.15, 6.15, 2.92)
    _add_fitted_image(s7, "22_product_novelty_vs_intention.png", 0.35, 4.15, 5.75, 2.90)
    _add_card(
        s7,
        left=6.25,
        top=4.15,
        width=6.73,
        height=2.90,
        title="What We Found About Sales & Discounts",
        bullets=[
            "Live Sales Boost Buying: Without a sale, only 43.8% buy — jumping to 50.9% in Regular Sales, 60.0% in Flash Sales, and 65.2% in Festival Sales.",
            "Bigger Discounts Convert More: Buying rises step-by-step from 43.8% (0% off) to 55.9% (16–30% off) and 69.4% (46–70% off).",
            "Clearance & New Items Beat Regular Stock: Shoppers buy more on Clearance (53.3%) and New Arrivals (52.1%) than Regular Items (49.5%).",
        ],
        font_size=12.3,
    )

    # ==================================================================
    # Slide 8: EDA (4/4) — Simple-Word Trust Boosters vs. Buying Blockers
    # ==================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s8,
        slide_num=8,
        section_tag="Section 2 • Exploratory Data Analysis (PBL Stage 5 — Part 4 of 4)",
        title_text="EDA Finding 4: Trust Pushes Buying Up; Cart Abandonment Pulls It Down",
        subtitle_text="Customer trust and easy returns multiply buying, while cart abandonment and shipping worry block it",
    )
    # Left: Huge Correlation Heatmap (5.25 x 4.36 in) + summary card below
    _add_fitted_image(s8, "12_correlation_heatmap.png", 0.35, 1.14, 5.65, 4.36)
    _add_card(
        s8,
        left=0.35,
        top=5.52,
        width=5.65,
        height=1.56,
        title="Top Buying Boosters vs. Blockers",
        bullets=[
            "Trust Multiplies Buying (3.5×): 21.6% buy at 1/5 trust vs. 77.3% at 5/5.",
            "Top Boosters: Pages viewed, payment/return trust & regular habit.",
            "Top Blockers: Past cart abandonment & high shipping-cost worry.",
        ],
        font_size=11.8,
    )
    # Right: Stacked enlarged Payment Trust (4.87 x 2.88 in) & Cramér's V (4.78 x 2.94 in)
    _add_fitted_image(s8, "10_payment_trust_vs_intention.png", 6.15, 1.14, 6.83, 2.88)
    _add_fitted_image(s8, "13_categorical_associations_cramers_v.png", 6.15, 4.10, 6.83, 2.94)

    # ==================================================================
    # Slide 9: Data Preprocessing, Train-Test Split & Leakage Prevention
    # ==================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s9,
        slide_num=9,
        section_tag="Section 3 • Data Preprocessing & Experimental Practice (PBL Stages 6 & 9, Sec 15)",
        title_text="Data Preprocessing Architecture & Leakage Prevention",
        subtitle_text="Unified Scikit-learn ColumnTransformer fitted strictly on the 10,000-row stratified training set",
    )
    prep_rows = [
        [
            "Numerical (6) + Engineered (5) + Attitude Ratings (9)",
            "SimpleImputer('median')",
            "StandardScaler() (0 mean, 1 SD)",
            "Median resists right-skewed browsing outliers; scaling required for L2 Logistic Regression.",
        ],
        [
            "Ordinal Categoricals (3): frequency, ₹ spend, abandonment",
            "SimpleImputer('most_frequent')",
            "OrdinalEncoder + StandardScaler()",
            "Preserves natural rank order (<₹4,000 -> >₹35,000; Never -> Always) on a standardized scale.",
        ],
        [
            "Nominal Categoricals (5) & Binary Flags (2)",
            "SimpleImputer('most_frequent')",
            "OneHotEncoder(drop='first')",
            "Prevents artificial ordering across nominal groups and avoids dummy multicollinearity.",
        ],
    ]
    _add_table(
        s9,
        headers=["Feature Branch", "Imputation", "Encoding & Scaling", "Technical Justification"],
        rows=prep_rows,
        left=0.35,
        top=1.16,
        width=12.63,
        height=3.08,
        font_size=12,
        col_widths=[3.10, 2.25, 2.75, 4.53],
    )
    _add_card(
        s9,
        left=0.35,
        top=4.34,
        width=12.63,
        height=2.70,
        title="Strict Data Leakage Prevention Protocol (Section 15 Compliance — Unit-Tested)",
        bullets=[
            "1. Deduplicate First: Remove 45 exact duplicates prior to splitting so identical profiles never span Train and Test.",
            "2. Strip Identifier & Target: Exclude `synthetic_customer_id` and `purchase_intention` (`verify_no_leakage_columns`).",
            "3. Stratified Split Before Fitting: 11,000 unique rows -> 10,000 Train + 1,000 Untouched Test (`seed=42`, 50.85% / 49.15% preserved).",
            "4. Unified Pipeline: Imputers, encoders, scalers, and feature engineering fit strictly inside each 5-fold CV training fold.",
        ],
        font_size=12.5,
    )

    # ==================================================================
    # Slide 10: Feature Engineering & Feature Selection
    # ==================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s10,
        slide_num=10,
        section_tag="Section 3 • Feature Engineering & Selection (PBL Stages 7–8)",
        title_text="Domain Feature Engineering & Feature Selection",
        subtitle_text="Custom `BehavioralFeatureEngineer` (+5 composite indices) + statistical & variance filtering (40 features)",
    )
    fe_rows = [
        [
            "engagement_intensity_index",
            "pages_viewed_per_session × ln(1 + average_session_duration_seconds)",
            "Combines browsing breadth and log-damped dwell time.",
        ],
        [
            "trust_and_usability_score",
            "Mean(payment_trust, return_confidence, usability, payment_options)",
            "Summarizes overall platform security & UX confidence.",
        ],
        [
            "price_promo_affinity_score",
            "discount_sensitivity × (1.5 if promotion_seen == 'Yes' else 1.0)",
            "Captures synergy between price sensitivity and active promos.",
        ],
        [
            "friction_vulnerability_score",
            "shipping_cost_sensitivity + (6 − return_policy_confidence)",
            "Quantifies checkout abandonment risk from shipping/return friction.",
        ],
        [
            "orders_per_session_ratio",
            "previous_online_orders_90d / (3 × sessions_last_30_days + 1)",
            "Measures historical visit-to-order conversion efficiency.",
        ],
    ]
    _add_table(
        s10,
        headers=["Engineered Feature", "Mathematical Formula", "Behavioural Rationale"],
        rows=fe_rows,
        left=0.35,
        top=1.16,
        width=12.63,
        height=3.55,
        font_size=12,
        col_widths=[2.95, 5.05, 4.63],
    )
    _add_card(
        s10,
        left=0.35,
        top=4.80,
        width=12.63,
        height=2.24,
        title="Multi-Stage Feature Selection Justification (PBL Stage 8)",
        bullets=[
            "Statistical Screening: Verified univariate relevance via Spearman ρ, Mann-Whitney U, and Cramér's V.",
            "Collinearity & Variance Control: Dropped `synthetic_customer_id`, applied `OneHotEncoder(drop='first')`, and enforced `VarianceThreshold(0.0)` (retaining all 40 active transformed features).",
            "Model-Based Validation: L2 regularization (`C=1.0`) shrinks noisy dummy weights, verified via test permutation F1 drop.",
        ],
        font_size=12.5,
    )

    # ==================================================================
    # Slide 11: Models Developed & Evaluation Metrics Justification
    # ==================================================================
    s11 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s11,
        slide_num=11,
        section_tag="Section 4 • Models Developed & Metrics (PBL Stages 10–12, Sec 9)",
        title_text="Baseline, Selected ML Algorithms & Evaluation Metrics",
        subtitle_text="Comparing linear, rule-based, and ensemble classifiers across problem-appropriate metrics",
    )
    algo_rows = [
        [
            "Baseline: DummyClassifier",
            "Majority-prior benchmark",
            "Predicts 'High' (50.85%) for all inputs; sets minimum skill floor (Recall Low = 0.0, F1 = 0.6746).",
        ],
        [
            "Model 1: Logistic Regression",
            "Linear probabilistic (L2)",
            "Fits additive behavioural signals; outputs calibrated P(High) and interpretable weights.",
        ],
        [
            "Model 2: Decision Tree (CART)",
            "Nonlinear rule tree",
            "Captures threshold splits (`if/else`) and illustrates overfitting vs. depth/leaf pruning.",
        ],
        [
            "Model 3: Random Forest",
            "Bagged tree ensemble",
            "Averages decorrelated trees (`max_features='sqrt'`) to model interactions with low variance.",
        ],
    ]
    _add_table(
        s11,
        headers=["Model Family", "Paradigm", "Why Suitable for Online Shopping Intention"],
        rows=algo_rows,
        left=0.35,
        top=1.16,
        width=12.63,
        height=3.05,
        font_size=12,
        col_widths=[3.05, 2.65, 6.93],
    )
    _add_card(
        s11,
        left=0.35,
        top=4.30,
        width=12.63,
        height=2.74,
        title="Why These Evaluation Metrics Are Appropriate (Section 9 Requirement)",
        bullets=[
            "Primary Metric — F1-Score ('High'): Balances Precision (avoiding wasted promo discounts on non-buyers, FP) and Recall (avoiding missed convertible shoppers, FN).",
            "Precision & Recall: Precision (76.74%) prevents wasting promotional margin on non-buyers (FP); Recall (77.80%) captures convertible buyers (FN).",
            "Accuracy & Confusion Matrix: Valid alongside F1 due to balanced classes (50.85% / 49.15%), while decomposing FP vs. FN business costs on the 1,000-row untouched test set.",
        ],
        font_size=12.5,
    )

    # ==================================================================
    # Slide 12: Hyperparameter Tuning & Overfitting Analysis (+2pt table/card)
    # ==================================================================
    s12 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s12,
        slide_num=12,
        section_tag="Section 5 • Hyperparameter Tuning & Cross-Validation (PBL Stage 13, Viva Sec 19)",
        title_text="Hyperparameter Tuning (5-Fold Stratified CV) & Fit Diagnosis",
        subtitle_text="GridSearchCV executed strictly on 10,000 training rows optimizing F1-Score — proving overfitting control",
    )
    diag_map = {
        "Baseline (Dummy Prior)": "Underfitting (Zero Skill)",
        "Logistic Regression (Default)": "Optimal Fit (0.0036 gap)",
        "Logistic Regression (Tuned)": "Optimal Fit (Winner)",
        "Decision Tree (Default)": "Severe Overfit (Train=1.0)",
        "Decision Tree (Tuned)": "Pruned (+0.065 CV F1)",
        "Random Forest (Default)": "Overfit (Train=1.0)",
        "Random Forest (Tuned)": "Regularized (+0.007 F1)",
    }
    space_short = {
        "Baseline (Dummy Prior)": "Fixed: strategy='prior'",
        "Logistic Regression (Default)": "Default: C=1.0, l2, lbfgs",
        "Logistic Regression (Tuned)": "C ∈ {0.05..5.0}, weight ∈ {None,bal}",
        "Decision Tree (Default)": "Default: depth=None, leaf=1",
        "Decision Tree (Tuned)": "gini/ent, depth ∈ {4..10}, leaf ∈ {5,10,20}",
        "Random Forest (Default)": "Default: n_est=100, depth=None",
        "Random Forest (Tuned)": "n_est ∈ {120,180}, depth ∈ {8,12,None}, leaf ∈ {2,6}",
    }
    best_short = {
        "Baseline (Dummy Prior)": "strategy='prior'",
        "Logistic Regression (Default)": "C=1.0, l2, lbfgs",
        "Logistic Regression (Tuned)": "C=1.0, weight=None, lbfgs",
        "Decision Tree (Default)": "depth=None, leaf=1, split=2",
        "Decision Tree (Tuned)": "gini, depth=6, leaf=10, split=10",
        "Random Forest (Default)": "n_est=100, depth=None, sqrt",
        "Random Forest (Tuned)": "n_est=180, leaf=6, split=14, sqrt",
    }
    tune_rows = []
    for _, r in exp_df.iterrows():
        m_name = str(r["model_name"])
        tune_rows.append(
            [
                m_name,
                space_short.get(m_name, ""),
                best_short.get(m_name, ""),
                f"{r['train_f1_mean']:.4f}",
                f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}",
                f"{r['cv_accuracy_mean']:.4f}",
                diag_map.get(m_name, ""),
            ]
        )
    _add_table(
        s12,
        headers=[
            "Model Configuration",
            "Search Space (5-Fold CV)",
            "Selected Parameters",
            "Train F1",
            "5-Fold CV F1",
            "CV Accuracy",
            "Fit Diagnosis",
        ],
        rows=tune_rows,
        left=0.35,
        top=1.15,
        width=12.63,
        height=4.28,
        font_size=10.8,
        col_widths=[2.15, 2.65, 2.35, 0.88, 1.55, 0.85, 2.20],
        highlight_rows=[1, 2],
    )
    _add_card(
        s12,
        left=0.35,
        top=5.50,
        width=12.63,
        height=1.54,
        title="Key Hyperparameter Tuning Takeaways",
        bullets=[
            "Overfitting Fixed: Unpruned Decision Tree memorized training folds (`Train F1 = 1.0000`, `CV F1 = 0.6645`); pruning (`max_depth=6, min_samples_leaf=10`) lifted CV F1 to `0.7292` and CV Accuracy from `0.6584` to `0.7207`.",
            "Linear Optimality: Logistic Regression (`C=1.0`) achieved top CV F1 (`0.7680 ± 0.0050`) with a minimal `0.0036` train-CV gap.",
        ],
        font_size=12,
    )

    # ==================================================================
    # Slide 13: Official Section 14 Model Comparison Table (+2pt text)
    # ==================================================================
    s13 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s13,
        slide_num=13,
        section_tag="Section 6 • Model Evaluation & Comparison (PBL Stages 14–15, Sec 14 Table)",
        title_text="Final Model Comparison Table (Untouched Test Set, N = 1,000)",
        subtitle_text=f"Selected Winner: {meta['selected_model_name']}  |  Test F1-Score = 0.7727  |  Test Accuracy = 76.70%",
    )
    obs_short = {
        "Baseline (Dummy Prior)": "0% Low recall; non-informative prior floor.",
        "Logistic Regression (Default)": "Best F1 & Accuracy; fast (1.25s), calibrated P(High).",
        "Logistic Regression (Tuned)": "GridSearchCV confirms C=1.0 is optimal.",
        "Decision Tree (Default)": "Severe overfitting (Train F1=1.0 -> Test 0.667).",
        "Decision Tree (Tuned)": "Depth/leaf pruning raises Test F1 to 0.747.",
        "Random Forest (Default)": "Bagging cuts single-tree variance (Test F1 0.765).",
        "Random Forest (Tuned)": "Strong runner-up (Test F1 0.763), 105× slower (131s).",
    }
    sec14_rows = []
    for _, r in comp_df.iterrows():
        m_name = str(r["Model"])
        sec14_rows.append(
            [
                m_name,
                best_short.get(m_name, str(r["Best Hyperparameters"])),
                f"CV F1: {r['Mean CV F1-Score']:.4f}\n(±{r['CV F1 Std']:.4f})",
                (
                    f"Acc: {r['Test Accuracy']:.3f} | Prec: {r['Test Precision']:.3f}\n"
                    f"Rec: {r['Test Recall']:.3f} | F1: {r['Test F1-Score']:.4f}"
                ),
                obs_short.get(m_name, str(r["Observations"])),
            ]
        )
    _add_table(
        s13,
        headers=[
            "Model",
            "Best Hyperparameters",
            "5-Fold CV Result",
            "Untouched Test Metrics (N = 1,000)",
            "Observations & Complexity",
        ],
        rows=sec14_rows,
        left=0.35,
        top=1.15,
        width=12.63,
        height=4.30,
        font_size=10.6,
        col_widths=[2.15, 2.25, 1.65, 3.35, 3.23],
        highlight_rows=[1, 2],
    )
    _add_card(
        s13,
        left=0.35,
        top=5.52,
        width=12.63,
        height=1.52,
        title="Justification of Final Selected Model (`Logistic Regression, C = 1.0`)",
        bullets=[
            "Top Empirical Performance: #1 in CV F1 (`0.7680`), Test Accuracy (`76.70%`), Test Precision (`76.74%`), Test Recall (`77.80%`), and Test F1 (`0.7727`).",
            "Simplicity, Speed & Calibration: Trains 105× faster than Tuned RF (`1.25s` vs. `131.1s`) with calibrated probabilities and transparent log-odds weights.",
        ],
        font_size=12,
    )

    # ==================================================================
    # Slide 14: Visual Model Comparison (Enlarged Diagram + +2pt)
    # ==================================================================
    s14 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s14,
        slide_num=14,
        section_tag="Section 6 • Visual Performance Comparison (PBL Stages 14–15)",
        title_text="Cross-Validation vs. Test Generalization & Performance Comparison",
        subtitle_text="Consistent out-of-sample alignment confirms zero data leakage and strong classification performance",
    )
    # Full-width model comparison bar chart across all 7 configurations
    _add_fitted_image(s14, "16_model_comparison_metrics.png", 0.60, 1.15, 12.13, 4.35)
    _add_card(
        s14,
        left=0.35,
        top=5.56,
        width=12.63,
        height=1.50,
        title="Visual Evaluation Insights",
        bullets=[
            "Zero Leakage Confirmed: 1,000-row Test F1 tracks 10,000-row 5-Fold CV F1 within < 0.008 (`0.7680` CV -> `0.7727` Test).",
            "Performance Leader: Logistic Regression achieves top Test F1 (`0.7727`), Test Accuracy (`76.70%`), and Test Precision (`76.74%`), beating Tuned Decision Tree (`0.7466` / `73.60%`) and Dummy Baseline (`0.6746` / `50.90%`).",
        ],
        font_size=12.5,
    )

    # ==================================================================
    # Slide 15: Confusion Matrices & Error Analysis (Enlarged Diagrams + +2pt)
    # ==================================================================
    s15 = prs.slides.add_slide(blank_layout)
    cc = err_data.get("confusion_counts", {})
    p_margin = err_data.get("probability_margin_analysis", {})
    _add_slide_chrome(
        s15,
        slide_num=15,
        section_tag="Section 7 • Error Analysis (PBL Stage 16)",
        title_text="Confusion Matrices & Test-Set Error Analysis",
        subtitle_text=f"Untouched Test Set (N = {err_data['test_set_size']}): {err_data['total_correct']} Correct (76.7%)  |  {err_data['total_misclassified']} Errors (FP = {cc.get('false_positives_fp')}, FN = {cc.get('false_negatives_fn')})",
    )
    # Enlarged left diagrams: width expanded from 7.55 -> 8.35 in (+22% area!)
    _add_fitted_image(s15, "17_confusion_matrices.png", 0.35, 1.15, 8.35, 2.38)
    _add_fitted_image(s15, "20_error_analysis_diagnostics.png", 0.35, 3.64, 8.35, 3.38)

    cm_rows = [
        ["True Neg (TN)", str(cc.get("true_negatives_tn", 371)), "Correct Low (<50%)"],
        ["True Pos (TP)", str(cc.get("true_positives_tp", 396)), "Correct High (>=50%)"],
        ["False Pos (FP)", str(cc.get("false_positives_fp", 120)), "Pred High, actual Low"],
        ["False Neg (FN)", str(cc.get("false_negatives_fn", 113)), "Pred Low, actual High"],
    ]
    _add_table(
        s15,
        headers=["Outcome", "N", "Meaning"],
        rows=cm_rows,
        left=8.82,
        top=1.15,
        width=4.16,
        height=2.14,
        font_size=11.5,
        col_widths=[1.48, 0.65, 2.03],
    )
    _add_card(
        s15,
        left=8.82,
        top=3.38,
        width=4.16,
        height=3.66,
        title="Root Causes of Errors",
        bullets=[
            f"Boundary Noise: {p_margin.get('pct_errors_within_0.35_to_0.65_boundary', 44.64)}% of errors occur near 50% (P ∈ [0.35, 0.65]).",
            "False Positives (120): Deep browsers (mean 8.2 pages) stalling on external price checks.",
            "False Negatives (113): Moderate browsers converting despite shipping sensitivity.",
        ],
        font_size=11.8,
    )

    # ==================================================================
    # Slide 16: Feature Importance (Enlarged +45% Diagram + +2pt Text)
    # ==================================================================
    s16 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s16,
        slide_num=16,
        section_tag="Section 7 • Model Interpretation (PBL Stage 17)",
        title_text="Model Interpretation & Multi-Method Feature Importance",
        subtitle_text="Triangulating Standardized Logistic Weights, Random Forest Gini MDI, and Test Permutation Importance",
    )
    # Enlarged diagram height 3.22 -> 3.86 in (renders 10.98 x 3.86 in — +45% area!)
    _add_fitted_image(s16, "19_feature_importance_comparison.png", 0.35, 1.14, 12.63, 3.86)

    raw_perm = imp_json.get("raw_feature_permutation_importance", [])[:5]
    perm_rows = [
        [str(i + 1), r["raw_feature"], f"{r['permutation_f1_drop_mean']:.4f}"]
        for i, r in enumerate(raw_perm)
    ]
    _add_table(
        s16,
        headers=["#", "Top Raw Feature (Test Permutation)", "F1 Drop"],
        rows=perm_rows,
        left=0.35,
        top=5.06,
        width=5.40,
        height=1.98,
        font_size=11.5,
        col_widths=[0.50, 3.65, 1.25],
    )
    _add_card(
        s16,
        left=5.88,
        top=5.06,
        width=7.10,
        height=1.98,
        title="Cross-Method Behavioural Findings",
        bullets=[
            "Logistic Coeffs: Cart abandonment (-), discount % (+), pages/session (+), payment trust (+).",
            "Random Forest MDI: Led by `engagement_intensity_index` and `trust_and_usability_score`.",
            "Test Permutation: Shuffling abandonment, pages/session, frequency & trust drops F1 most.",
        ],
        font_size=11.8,
    )

    # ==================================================================
    # Slide 17: 5-Pillar Behavioural Intention Profile (0–10 Scale)
    # ==================================================================
    s17_pil = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s17_pil,
        slide_num=17,
        section_tag="Section 8 • Behavioural Intelligence & Prescriptive Layer (Part 1 of 3)",
        title_text="5-Pillar Behavioural Intention Profile (0–10 Scale)",
        subtitle_text="Translating 25 raw shopper attributes into 5 normalized behavioural dimensions benchmarked against a typical shopper",
    )
    pillar_formula_rows = [
        [
            "1. Browsing Engagement",
            "pages_viewed, session_duration, sessions_30d",
            "10 × (0.45·Pages + 0.30·Duration + 0.25·Visits)",
            "Active session depth & 30-day repeat browsing effort",
        ],
        [
            "2. Platform Trust & UX",
            "payment_trust, return_confidence, usability, pay_options",
            "10 × (Mean_Rating − 1.0) / 4.0",
            "Confidence in payment security, returns & site ease",
        ],
        [
            "3. Offer & Deal Appeal",
            "discount_%, sale_event, promo_seen, novelty, disc_sens",
            "10 × (0.45·Disc + 0.25·Sale + 0.20·Promo + 0.10·Nov) × Adj",
            "Pull of live sales, markdowns & price sensitivity",
        ],
        [
            "4. Checkout Readiness",
            "cart_abandonment, shipping_sensitivity, return_conf",
            "10 × (0.50·LowAbandon + 0.30·LowShip + 0.20·ReturnConf)",
            "Ease of completing payment without cart drop-off",
        ],
        [
            "5. Habit & Loyalty",
            "frequency, ₹ spend_band, orders_90d, loyalty, wishlist",
            "10 × (0.30·Freq + 0.20·₹Spend + 0.25·Ord + 0.15·Loy + 0.10·Wish)",
            "Long-term repeat ordering & ₹ monthly spend habit",
        ],
    ]
    _add_table(
        s17_pil,
        headers=[
            "Behavioural Pillar",
            "Raw Inputs Combined",
            "Normalized Weighted Formula (0–10 Scale)",
            "What It Diagnoses",
        ],
        rows=pillar_formula_rows,
        left=0.35,
        top=1.16,
        width=12.63,
        height=3.80,
        font_size=11.3,
        col_widths=[2.25, 3.25, 4.23, 2.90],
    )
    _add_card(
        s17_pil,
        left=0.35,
        top=5.06,
        width=6.20,
        height=1.98,
        title="Diagnostic Score Tiers & Typical-Shopper Benchmark",
        bullets=[
            "Score Bands: Strong (>= 6.7 / 10), Moderate (4.0–6.6 / 10), Weak (< 4.0 / 10).",
            "Baseline Comparison: Benchmarks every visitor against a Typical Shopper (training median/mode) to compute Δ vs. Typical.",
            "Instant Summary: Flags Strongest Dimension (max) & Primary Bottleneck (min).",
        ],
        font_size=11.8,
    )
    _add_card(
        s17_pil,
        left=6.75,
        top=5.06,
        width=6.23,
        height=1.98,
        title="Checkout Friction Risk (/10) & Diagnostic Purpose",
        bullets=[
            "Friction Risk Formula: Checkout Friction Risk = 10.0 − Checkout Readiness (higher = greater last-mile cart drop-off risk).",
            "Why 5 Pillars? A raw buying % cannot distinguish low trust from weak deals — the 5 pillars isolate the exact obstacle.",
            "Downstream Role: Directly drives Shopper Persona rules & visual bar diagnostics.",
        ],
        font_size=11.8,
    )

    # ==================================================================
    # Slide 18: Shopper Persona Classification (8 Behavioural Archetypes)
    # ==================================================================
    s18_per = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s18_per,
        slide_num=18,
        section_tag="Section 8 • Behavioural Intelligence & Prescriptive Layer (Part 2 of 3)",
        title_text="Shopper Persona Classification (8 Behavioural Archetypes)",
        subtitle_text="Ordered rule-based priority cascade combining 5-Pillar scores and sensitivity triggers into actionable customer segments",
    )
    persona_rows = [
        [
            "1. Loyal Power Buyer",
            "Habit >= 6.5 & Trust >= 6.5 & Readiness >= 5.5",
            "Frequent, high-trust repeat shopper",
            "VIP loyalty perks & early launches (save margin)",
        ],
        [
            "2. Deal-Driven Bargain Hunter",
            "Disc_Sens >= 4 & (Deal >= 5.5 or Flash/Festival)",
            "Price-conscious; activated by live sales",
            "Flash countdowns, bundle offers & promo banners",
        ],
        [
            "3. Hesitant Window Shopper",
            "Engagement >= 5.0 & (Trust < 5.0 or Ready < 4.5)",
            "Browses deeply but stalls at checkout",
            "Security badges, verified reviews & easy returns",
        ],
        [
            "4. Friction-Blocked Abandoner",
            "Readiness < 4.2 & (Ship_Sens >= 4 or Often/Always)",
            "Drops off due to delivery fees / return risk",
            "Free-delivery threshold nudge & 1-click checkout",
        ],
        [
            "5. Trust-Cautious Skeptic",
            "Trust & UX < 4.2",
            "Low confidence in payment safety or UX",
            "Cash on Delivery (COD), SSL seals & 7-day returns",
        ],
        [
            "6. Deal-Waiting Price Seeker",
            "Disc_Sens >= 4 & Deal Appeal < 3.5",
            "Bargain seeker visiting without an active deal",
            "First-order coupon & wishlist price-drop alerts",
        ],
        [
            "7. Casual Low-Intent Visitor",
            "Engagement < 3.0 & Habit & Loyalty < 3.5",
            "Light session activity & low immediate urgency",
            "Trending bestsellers & welcome offer nudge",
        ],
        [
            "8. Balanced Mid-Funnel Explorer",
            "Fallback (else — moderate across pillars)",
            "Moderate engagement & platform trust",
            "Targeted product suggestions & mild reassurance",
        ],
    ]
    _add_table(
        s18_per,
        headers=[
            "Priority & Persona",
            "Exact Threshold Rule (0–10 Pillars & Inputs)",
            "Behavioural Profile",
            "Targeted E-Commerce Action",
        ],
        rows=persona_rows,
        left=0.35,
        top=1.15,
        width=12.63,
        height=4.34,
        font_size=10.6,
        col_widths=[2.45, 3.88, 3.15, 3.15],
        highlight_rows=[0, 3],
    )
    _add_card(
        s18_per,
        left=0.35,
        top=5.57,
        width=12.63,
        height=1.47,
        title="How Persona Classification Works (`classify_shopper_persona` in `src/recommend.py`)",
        bullets=[
            "Ordered Priority Cascade (if / elif / else): Rules execute top-to-bottom (1 → 8) so loyal habits and critical checkout/trust bottlenecks take clear precedence.",
            "Bridges ML & Marketing: While Logistic Regression outputs buying probability P(High), the Persona dictates the exact UI messaging and promotional playbook.",
        ],
        font_size=11.8,
    )

    # ==================================================================
    # Slide 19: Recommended Conversion Strategy (Greedy What-If Engine)
    # ==================================================================
    s19_rec = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s19_rec,
        slide_num=19,
        section_tag="Section 8 • Behavioural Intelligence & Prescriptive Layer (Part 3 of 3)",
        title_text="Recommended Conversion Strategy: Greedy What-If Optimization",
        subtitle_text="Moving from Predictive ML to Prescriptive AI — ranking 12 controllable business levers by projected buying lift",
    )
    _add_card(
        s19_rec,
        left=0.35,
        top=1.15,
        width=6.15,
        height=2.66,
        title="3-Step Greedy What-If Algorithm (`recommend_actions`)",
        bullets=[
            "1. Baseline Score: Query saved ML pipeline on current profile -> P_base = predict_proba(x)[1].",
            "2. Single-Lever What-Ifs: Simulate 12 controllable levers -> Δ_pp = (P_new − P_base) × 100.",
            "3. Greedy 3-Step Plan: Pick max Δ_pp lever, update profile, and re-query the pipeline sequentially to respect Sigmoid saturation.",
        ],
        font_size=11.6,
    )
    _add_fitted_image(s19_rec, DEMO_CONVERSION_FIG_PATH, 0.35, 3.90, 6.15, 3.14)

    lever_rows = [
        [
            "Trust & Returns (2)",
            "Security badges / Easy returns",
            "payment_trust +2 | return_conf +2",
        ],
        [
            "Shipping & Cart (2)",
            "Free shipping / Cart recovery",
            "ship_sens −2 | abandonment −1 lvl",
        ],
        [
            "UX & Payments (2)",
            "1-click flow / UPI, COD, EMI",
            "usability +2 | pay_options +2",
        ],
        [
            "Sale Activation (2)",
            "Regular 15% / Flash >=30% sale",
            "sale_event -> Regular / Flash Sale",
        ],
        [
            "Promo & Depth (2)",
            "Session banner / +10% discount",
            "promo_seen -> Yes | discount +10 pp",
        ],
        [
            "Discovery Nudges (2)",
            "Wishlist save / New Arrival tag",
            "wishlist -> Yes | novelty -> New",
        ],
    ]
    _add_table(
        s19_rec,
        headers=["Lever Group (12)", "Platform Intervention", "Simulated Feature Shift"],
        rows=lever_rows,
        left=6.65,
        top=1.15,
        width=6.33,
        height=4.26,
        font_size=10.8,
        col_widths=[1.82, 2.21, 2.30],
    )
    _add_card(
        s19_rec,
        left=6.65,
        top=5.50,
        width=6.33,
        height=1.54,
        title="Prescriptive Design Safeguards",
        bullets=[
            "Controllable Features Only: Never alters fixed demographics (age, region, device) or past order counts.",
            "Early Stopping: Halts when marginal gain <= 0.1 pp or intention is already near maximum (~100%).",
        ],
        font_size=11.5,
    )

    # ==================================================================
    # Slide 20: Live Demo — Enlarged 5-Pillar Diagram + +2pt Text
    # ==================================================================
    s20 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s20,
        slide_num=20,
        section_tag="Section 9 • Final Model Prediction & Live Demonstration (PBL Stage 18)",
        title_text="Live Demo: Online Shopping Intention & Behaviour Analyzer",
        subtitle_text="Deployable Streamlit app (`streamlit run app.py`) demonstrated on an unseen Mid-Funnel Shopper",
    )
    top_down = (
        f"{demo_exp['holding_probability_down'][0]['label']} ({demo_exp['holding_probability_down'][0]['impact_pp']:+.1f} pp)"
        if demo_exp["holding_probability_down"]
        else "None"
    )
    top_up = (
        f"{demo_exp['pushing_probability_up'][0]['label']} ({demo_exp['pushing_probability_up'][0]['impact_pp']:+.1f} pp)"
        if demo_exp["pushing_probability_up"]
        else "None"
    )
    step_lines = [
        f"  - Step {s['step']}: {s['title']} -> {s['probability_after_step_percent']:.1f}% ({s['step_gain_pp']:+.1f} pp)"
        for s in demo_plan["combined_plan"]
    ]
    _add_card(
        s20,
        left=0.35,
        top=1.15,
        width=5.95,
        height=5.90,
        title=f"Unseen Profile: '{demo_name}'",
        bullets=[
            f"1. Diagnostic: Buying Chance = {demo_exp['probability_high_percent']:.1f}% ({demo_exp['band']}) | Friction Risk = {demo_persona['checkout_friction_risk']:.1f}/10.",
            f"2. Shopper Persona: {demo_persona['persona']} — {demo_persona['description']}",
            f"3. Drivers: Blocker = {top_down} | Driver = {top_up}.",
            f"4. Top Conversion Plan ({demo_plan['baseline_probability_percent']:.1f}% -> {demo_plan['projected_probability_percent']:.1f}%, +{demo_plan['total_gain_pp']:.1f} pp):",
            *step_lines,
        ],
        font_size=12.3,
    )
    # Enlarged 5-Pillar diagram box: 6.53 x 4.66 in (up from 5.88 x 4.45 in)
    _add_fitted_image(s20, DEMO_PILLAR_FIG_PATH, 6.45, 1.15, 6.53, 4.66)
    _add_card(
        s20,
        left=6.45,
        top=5.87,
        width=6.53,
        height=1.18,
        title="5-Pillar Summary (Shown Below Bar Graph)",
        bullets=[
            f"Strongest: {demo_persona['strongest_pillar']}  |  Bottleneck: {demo_persona['primary_bottleneck']}"
        ],
        font_size=12,
    )

    # ==================================================================
    # Slide 21: Conclusion, Limitations, Future Work & Tools Stack (+2pt)
    # ==================================================================
    s21 = prs.slides.add_slide(blank_layout)
    _add_slide_chrome(
        s21,
        slide_num=21,
        section_tag="Section 10 • Conclusion, Limitations & Future Work (PBL Stage 19, Sec 16–17)",
        title_text="Conclusion, Limitations, Future Scope & Tech Stack",
        subtitle_text="Summarizing end-to-end findings, methodological boundaries, and production roadmap",
    )
    _add_card(
        s21,
        left=0.35,
        top=1.16,
        width=6.20,
        height=2.88,
        title="1. Conclusion & Key Findings",
        bullets=[
            "Completed full 19-stage leakage-free ML pipeline on 11,000 profiles (10k Train / 1k Test, ₹ spend tiers).",
            "Logistic Regression (`C=1.0`) achieved top generalization (`CV F1 = 0.7680`, `Test F1 = 0.7727`, `Test Acc = 76.70%`).",
            "Built an interactive Behavioural Analyzer with 0–10 5-Pillar bars, Shopper Personas & What-If conversion plans.",
        ],
        font_size=12,
    )
    _add_card(
        s21,
        left=6.75,
        top=1.16,
        width=6.23,
        height=2.88,
        title="2. Limitations (Transparency)",
        bullets=[
            "Synthetic Data Scope: 100% synthetic (`seed=42`); metrics and action lifts reflect simulation recovery, not causal field trials.",
            "50% Boundary Overlap: Stochastic noise causes irreducible overlap in `P ∈ [0.35, 0.65]` (44.64% of errors).",
            "Static Snapshot: Uses session aggregates & 1–5 Likert ratings rather than sequential click timestamps.",
        ],
        font_size=12,
    )
    _add_card(
        s21,
        left=0.35,
        top=4.14,
        width=6.20,
        height=2.90,
        title="3. Future Improvements",
        bullets=[
            "Empirical Clickstream Validation: Benchmark on real production logs and public UCI/Kaggle telemetry.",
            "Profit-Aware Thresholds: Optimize cutoffs using promotional margin cost matrices instead of fixed 50%.",
            "Sequential Models & A/B Testing: Model click sequences and validate recommended actions via live A/B tests.",
        ],
        font_size=12,
    )
    _add_card(
        s21,
        left=6.75,
        top=4.14,
        width=6.23,
        height=2.90,
        title="4. Tools, Tech Stack & Citation (Sec 16–17)",
        bullets=[
            "ML Stack: Python 3.11, NumPy, Pandas, Scikit-learn (`Pipeline`, `ColumnTransformer`, `GridSearchCV`), Matplotlib, Seaborn.",
            "App & Testing: Jupyter Notebook, Streamlit (`app.py`), Pytest (21 automated tests), python-pptx.",
            "Citation: Inspired by Sakar et al. (2019), UCI Online Shoppers Purchasing Intention Dataset.",
        ],
        font_size=12,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        prs.save(str(output_path))
        if output_path.resolve() != SYNCED_PPTX_PATH.resolve():
            try:
                shutil.copy2(output_path, SYNCED_PPTX_PATH)
            except PermissionError:
                pass
        return output_path
    except PermissionError:
        fallback_path = output_path.with_name("Final_Presentation_MLE_PBL_Updated.pptx")
        prs.save(str(fallback_path))
        print(f"Notice: Primary presentation file is currently open in PowerPoint. Saved updated deck to: {fallback_path}")
        return fallback_path


if __name__ == "__main__":
    saved = build_presentation()
    print(f"Final presentation saved to: {saved}")
    print(f"Synced copy updated at: {SYNCED_PPTX_PATH}")
