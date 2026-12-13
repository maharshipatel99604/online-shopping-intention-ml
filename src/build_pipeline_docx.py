"""Build a formatted Microsoft Word (.docx) study & mastery document from
`reports/Complete_ML_Pipeline_In_Depth_Guide.md` using pure-Python ECMA-376 WordprocessingML
plus embedded high-DPI project diagrams.

Output:
- `reports/Complete_ML_Pipeline_In_Depth_Guide.docx`
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image

from src.utils import FIGURES_DIR, REPORTS_DIR

MD_SOURCE_PATH: Path = REPORTS_DIR / "Complete_ML_Pipeline_In_Depth_Guide.md"
DOCX_OUTPUT_PATH: Path = REPORTS_DIR / "Complete_ML_Pipeline_In_Depth_Guide.docx"
FLOWCHART_FIG_PATH: Path = FIGURES_DIR / "25_complete_19_stage_pipeline_flowchart.png"

EMU_PER_INCH: int = 914400


def _generate_pipeline_flowchart_png(out_path: Path) -> Path:
    """Render a crisp 19-stage ML pipeline visual diagram for embedding in the Word document."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.6, 6.5), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    boxes = [
        (0.20, 8.75, 9.60, 0.92, "#1E3A8A", "#FFFFFF",
         "Stages 1–3: Problem Definition, Dataset Acquisition & 27-Column Schema",
         "11,045 Raw Rows × 27 Columns  |  Indian Rupee (₹) Spend Bands  |  Binary Target: Low (<50%) vs. High (>=50%)"),
        (0.20, 7.52, 9.60, 0.92, "#EFF6FF", "#0F172A",
         "Stages 4–5: Automated Data Quality Audit, Outlier Analysis & EDA (23 Plots)",
         "1,143 Missing Cells (7 Cols)  |  45 Exact Duplicates Removed → 11,000 Unique Profiles  |  Power-Shopper Outliers Retained"),
        (0.20, 6.29, 9.60, 0.92, "#DBEAFE", "#1E3A8A",
         "Stage 9 (Leakage Guard): Stratified Train–Test Split BEFORE Any Fitting",
         "10,000 Training Profiles (50.85% High)   |   1,000 Untouched Test Profiles Locked Away (50.90% High)"),
        (0.20, 5.06, 9.60, 0.92, "#EFF6FF", "#0F172A",
         "Stages 6–8: Scikit-learn Preprocessing, 5 Engineered Features & Selection",
         "BehavioralFeatureEngineer (+5 Scores) → 5-Branch ColumnTransformer → VarianceThreshold(0.0) = 40 Final Features"),
        (0.20, 3.83, 9.60, 0.92, "#EFF6FF", "#0F172A",
         "Stages 10–13: Baseline + 3 ML Families + 5-Fold Stratified GridSearchCV",
         "Dummy Prior  |  Logistic Regression  |  Decision Tree (Overfitting Cured: Depth=6)  |  Random Forest (180 Trees)"),
        (0.20, 2.60, 9.60, 0.92, "#DBEAFE", "#1E3A8A",
         "Stages 14–17: Untouched Test Evaluation, Comparison, Error Analysis & Importance",
         "Winner: Logistic Regression (C=1.0) → Test ROC-AUC = 0.8516, Test F1 = 0.7727, Test Acc = 76.70% (TN=371, TP=396)"),
        (0.20, 1.37, 9.60, 0.92, "#0F172A", "#FFFFFF",
         "Stages 18–19: Live Streamlit Web Analyzer (app.py) & Actionable Conclusions",
         "Buying Chance %  |  Shopper Persona  |  0–10 5-Pillar Behavioural Bar Graph  |  Top 3 Personalized Conversion Actions"),
    ]

    for idx, (x, y, w, h, bg, fg, title, sub) in enumerate(boxes):
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=bg,
            edgecolor="#2563EB" if bg not in ("#1E3A8A", "#0F172A") else bg,
            linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=fg,
        )
        sub_color = "#DBEAFE" if bg in ("#1E3A8A", "#0F172A") else "#334155"
        ax.text(
            x + w / 2,
            y + h * 0.28,
            sub,
            ha="center",
            va="center",
            fontsize=8.3,
            color=sub_color,
        )
        if idx < len(boxes) - 1:
            next_y_top = boxes[idx + 1][1] + boxes[idx + 1][3]
            ax.annotate(
                "",
                xy=(5.0, next_y_top + 0.03),
                xytext=(5.0, y - 0.03),
                arrowprops=dict(arrowstyle="-|>", color="#2563EB", lw=1.8, mutation_scale=13),
            )

    ax.text(
        5.0,
        0.55,
        "Zero Data Leakage Guaranteed: Deduplicate → Drop ID → Stratified Split → Fit All Transformers Inside Pipeline on Training Folds Only",
        ha="center",
        va="center",
        fontsize=8.7,
        fontweight="bold",
        color="#1E3A8A",
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _clean_latex_to_readable(expr: str) -> str:
    """Convert inline/display LaTeX math snippets into clean human-readable Unicode notation."""
    s = expr.strip()
    # Replace \text{...} and \mathbf{...}
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathcal\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\_", "_")

    # Handle \begin{cases} ... \end{cases}
    def _cases_repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        parts = [p.strip() for p in inner.split(r"\\") if p.strip()]
        cleaned_parts = [p.replace("&", " ") for p in parts]
        return "(" + " ; ".join(cleaned_parts) + ")"

    s = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}", _cases_repl, s, flags=re.DOTALL)

    # Handle \frac{A}{B}
    while r"\frac{" in s:
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        if s_new == s:
            break
        s = s_new

    replacements = {
        r"\hat{p}": "p̂",
        r"\hat{y}": "ŷ",
        r"\tau^*": "τ*",
        r"\times": "×",
        r"\rightarrow": "→",
        r"\to": "→",
        r"\pm": "±",
        r"\in": "∈",
        r"\mid": "|",
        r"\approx": "≈",
        r"\neq": "≠",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\gg": ">>",
        r"\ln": "ln",
        r"\sigma": "σ",
        r"\mu": "μ",
        r"\rho": "ρ",
        r"\lambda": "λ",
        r"\sum": "∑",
        r"\sqrt{40}": "√40",
        r"^\top": "ᵀ",
        r"10^{-278}": "10⁻²⁷⁸",
        r"10^{-236}": "10⁻²³⁶",
        r"10^{-72}": "10⁻⁷²",
        r"e^{-z}": "e⁻ᶻ",
        r"e^{-0.507}": "e⁻⁰·⁵⁰⁷",
        r"e^{0.380}": "e⁰·³⁸⁰",
        r"Q_{75}": "Q75",
        r"Q_{25}": "Q25",
        r"w_1": "w₁",
        r"w_2": "w₂",
        r"w_j^2": "wⱼ²",
        r"w_j": "wⱼ",
        r"x_1": "x₁",
        r"x_2": "x₂",
        r"\{": "{",
        r"\}": "}",
        r"\;": " ",
        r"\,": " ",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)

    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_inline_math_in_line(line: str) -> str:
    """Replace $...$ inline math expressions (while preserving code spans) with readable Unicode."""
    # Split by backticks first so we never touch inline code
    segments = re.split(r"(`[^`]+`)", line)
    out: List[str] = []
    for seg in segments:
        if seg.startswith("`") and seg.endswith("`"):
            out.append(seg)
        else:
            seg_clean = re.sub(
                r"\$([^$]+)\$",
                lambda m: _clean_latex_to_readable(m.group(1)),
                seg,
            )
            out.append(seg_clean)
    return "".join(out)


def _make_run_xml(
    text: str,
    bold: bool = False,
    italic: bool = False,
    code: bool = False,
    color: str = "1E293B",
    size_pt: float = 10.5,
    font_name: Optional[str] = None,
) -> str:
    """Build a valid WordprocessingML <w:r> element following strict ECMA-376 rPr ordering."""
    if not text:
        return ""
    sz_half_pts = int(round(size_pt * 2))
    fam = font_name or ("Consolas" if code else "Calibri")
    rpr_parts = [
        f'<w:rFonts w:ascii="{fam}" w:hAnsi="{fam}" w:cs="{fam}"/>',
    ]
    if bold:
        rpr_parts.append("<w:b/>")
    if italic:
        rpr_parts.append("<w:i/>")
    rpr_parts.append(f'<w:color w:val="{color}"/>')
    rpr_parts.append(f'<w:sz w:val="{sz_half_pts}"/><w:szCs w:val="{sz_half_pts}"/>')
    if code:
        rpr_parts.append('<w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/>')

    escaped = escape(text)
    return (
        f"<w:r><w:rPr>{''.join(rpr_parts)}</w:rPr>"
        f'<w:t xml:space="preserve">{escaped}</w:t></w:r>'
    )


def _render_inline_runs(
    text: str,
    base_color: str = "1E293B",
    base_size_pt: float = 10.5,
    force_bold: bool = False,
) -> str:
    """Parse **bold**, *italic*, and `code` tokens into WordprocessingML <w:r> runs."""
    line = _normalize_inline_math_in_line(text)
    line = line.replace("<br/>", " | ").replace("<br>", " | ")

    # Tokenize inline markdown: `code`, **bold**, *italic*
    token_pattern = re.compile(r"(`[^`]+`|\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    runs: List[str] = []

    for m in token_pattern.finditer(line):
        if m.start() > pos:
            runs.append(
                _make_run_xml(
                    line[pos : m.start()],
                    bold=force_bold,
                    color=base_color,
                    size_pt=base_size_pt,
                )
            )
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            runs.append(
                _make_run_xml(
                    inner,
                    bold=force_bold,
                    code=True,
                    color="0F172A" if base_color != "FFFFFF" else "FFFFFF",
                    size_pt=max(9.0, base_size_pt - 0.5),
                )
            )
        elif tok.startswith("***") and tok.endswith("***"):
            runs.append(
                _make_run_xml(
                    tok[3:-3],
                    bold=True,
                    italic=True,
                    color=base_color,
                    size_pt=base_size_pt,
                )
            )
        elif tok.startswith("**") and tok.endswith("**"):
            # Nested backticks inside **...**
            inner = tok[2:-2]
            sub_parts = re.split(r"(`[^`]+`)", inner)
            for sp in sub_parts:
                if sp.startswith("`") and sp.endswith("`"):
                    runs.append(
                        _make_run_xml(
                            sp[1:-1],
                            bold=True,
                            code=True,
                            color="0F172A" if base_color != "FFFFFF" else "FFFFFF",
                            size_pt=max(9.0, base_size_pt - 0.5),
                        )
                    )
                elif sp:
                    runs.append(
                        _make_run_xml(
                            sp,
                            bold=True,
                            color=base_color,
                            size_pt=base_size_pt,
                        )
                    )
        elif tok.startswith("*") and tok.endswith("*"):
            runs.append(
                _make_run_xml(
                    tok[1:-1],
                    bold=force_bold,
                    italic=True,
                    color=base_color,
                    size_pt=base_size_pt,
                )
            )
        pos = m.end()

    if pos < len(line):
        runs.append(
            _make_run_xml(
                line[pos:],
                bold=force_bold,
                color=base_color,
                size_pt=base_size_pt,
            )
        )
    return "".join(runs)


def _make_paragraph_xml(
    runs_xml: str,
    style: Optional[str] = None,
    keep_next: bool = False,
    space_before: int = 0,
    space_after: int = 110,
    line_spacing: int = 268,
    left_indent: int = 0,
    hanging_indent: int = 0,
    align: Optional[str] = None,
    fill_hex: Optional[str] = None,
    left_border_hex: Optional[str] = None,
    bottom_border_hex: Optional[str] = None,
) -> str:
    """Create a <w:p> with strict ECMA-376 <w:pPr> child element ordering."""
    ppr: List[str] = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if keep_next:
        ppr.append("<w:keepNext/>")
    if left_border_hex or bottom_border_hex:
        bdrs: List[str] = []
        if left_border_hex:
            bdrs.append(
                f'<w:left w:val="single" w:sz="24" w:space="10" w:color="{left_border_hex}"/>'
            )
        if bottom_border_hex:
            bdrs.append(
                f'<w:bottom w:val="single" w:sz="12" w:space="4" w:color="{bottom_border_hex}"/>'
            )
        ppr.append(f"<w:pBdr>{''.join(bdrs)}</w:pBdr>")
    if fill_hex:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    ppr.append(
        f'<w:spacing w:before="{space_before}" w:after="{space_after}" '
        f'w:line="{line_spacing}" w:lineRule="auto"/>'
    )
    if left_indent or hanging_indent:
        hang_attr = f' w:hanging="{hanging_indent}"' if hanging_indent else ""
        ppr.append(f'<w:ind w:left="{left_indent}"{hang_attr}/>')
    if align:
        ppr.append(f'<w:jc w:val="{align}"/>')

    return f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{runs_xml}</w:p>"


class ImageRegistry:
    """Track embedded PNG figures and generate WordprocessingML <w:drawing> blocks."""

    def __init__(self) -> None:
        self.items: List[Tuple[str, str, Path]] = []  # (rId, media_name, src_path)
        self._by_path: Dict[Path, Tuple[str, str]] = {}

    def register_and_make_paragraph(
        self, img_path: Path, caption: str, max_width_in: float = 6.5, max_height_in: float = 4.1
    ) -> str:
        if not img_path.exists():
            return ""
        resolved = img_path.resolve()
        if resolved in self._by_path:
            r_id, _ = self._by_path[resolved]
            idx = int(r_id.replace("rIdImg", ""))
        else:
            idx = len(self.items) + 1
            r_id = f"rIdImg{idx}"
            media_name = f"media/image{idx}.png"
            self.items.append((r_id, media_name, resolved))
            self._by_path[resolved] = (r_id, media_name)

        with Image.open(resolved) as im:
            px_w, px_h = im.size

        scale = min(max_width_in / float(px_w), max_height_in / float(px_h))
        disp_w_in = float(px_w) * scale
        disp_h_in = float(px_h) * scale
        cx = int(round(disp_w_in * EMU_PER_INCH))
        cy = int(round(disp_h_in * EMU_PER_INCH))

        drawing_xml = (
            "<w:r>"
            "<w:drawing>"
            '<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{idx}" name="Figure {idx}"/>'
            "<wp:cNvGraphicFramePr>"
            '<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
            "</wp:cNvGraphicFramePr>"
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            "<pic:nvPicPr>"
            f'<pic:cNvPr id="{idx}" name="image{idx}.png"/>'
            "<pic:cNvPicPr/>"
            "</pic:nvPicPr>"
            "<pic:blipFill>"
            f'<a:blip r:embed="{r_id}"/>'
            "<a:stretch><a:fillRect/></a:stretch>"
            "</pic:blipFill>"
            "<pic:spPr>"
            "<a:xfrm>"
            '<a:off x="0" y="0"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/>'
            "</a:xfrm>"
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            "</pic:spPr>"
            "</pic:pic>"
            "</a:graphicData>"
            "</a:graphic>"
            "</wp:inline>"
            "</w:drawing>"
            "</w:r>"
        )
        img_p = _make_paragraph_xml(
            drawing_xml, keep_next=True, space_before=120, space_after=40, align="center"
        )
        cap_runs = _make_run_xml(caption, italic=True, color="475569", size_pt=9.3)
        cap_p = _make_paragraph_xml(cap_runs, space_before=0, space_after=150, align="center")
        return img_p + cap_p


def _parse_markdown_table(table_lines: Sequence[str]) -> str:
    """Convert a Markdown pipe table into a full-width, styled WordprocessingML <w:tbl>."""
    rows_parsed: List[List[str]] = []
    for idx, raw_line in enumerate(table_lines):
        stripped = raw_line.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        # Skip separator row (--- | :---: | ---)
        if idx == 1 and all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells if c):
            continue
        rows_parsed.append(cells)

    if not rows_parsed:
        return ""

    num_cols = max(len(r) for r in rows_parsed)
    font_pt = 8.5 if num_cols >= 8 else (9.2 if num_cols >= 6 else 9.8)

    # Compute proportional column widths summing to 10,080 dxa (7.0 in content width)
    total_dxa = 10080
    col_weights: List[float] = []
    for c_idx in range(num_cols):
        max_len = max(
            (len(r[c_idx]) if c_idx < len(r) else 8) for r in rows_parsed
        )
        clamped = max(10.0, min(60.0, float(max_len)))
        col_weights.append(clamped ** 0.65)
    weight_sum = sum(col_weights)
    col_dxa = [max(650, int(round(total_dxa * w / weight_sum))) for w in col_weights]
    col_dxa[-1] += total_dxa - sum(col_dxa)

    tbl_grid = (
        "<w:tblGrid>"
        + "".join(f'<w:gridCol w:w="{w}"/>' for w in col_dxa)
        + "</w:tblGrid>"
    )

    tbl_pr = (
        "<w:tblPr>"
        f'<w:tblW w:w="{total_dxa}" w:type="dxa"/>'
        '<w:jc w:val="center"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="94A3B8"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        "</w:tblBorders>"
        "<w:tblCellMar>"
        '<w:top w:w="70" w:type="dxa"/>'
        '<w:left w:w="85" w:type="dxa"/>'
        '<w:bottom w:w="70" w:type="dxa"/>'
        '<w:right w:w="85" w:type="dxa"/>'
        "</w:tblCellMar>"
        '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
        "</w:tblPr>"
    )

    tr_xml_list: List[str] = []
    for r_idx, row in enumerate(rows_parsed):
        is_header = r_idx == 0
        padded = list(row) + [""] * (num_cols - len(row))
        is_winner_row = (not is_header) and any("★" in c or "Selected Winner" in c for c in padded)

        if is_header:
            bg = "1E3A8A"
            fg = "FFFFFF"
            tr_pr = "<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>"
        elif is_winner_row:
            bg = "DBEAFE"
            fg = "0F172A"
            tr_pr = "<w:trPr><w:cantSplit/></w:trPr>"
        else:
            bg = "FFFFFF" if r_idx % 2 == 1 else "F8FAFC"
            fg = "1E293B"
            tr_pr = "<w:trPr><w:cantSplit/></w:trPr>"

        tc_list: List[str] = []
        for col_i, c_text in enumerate(padded):
            runs = _render_inline_runs(
                c_text,
                base_color=fg,
                base_size_pt=font_pt,
                force_bold=is_header,
            )
            p_cell = _make_paragraph_xml(
                runs,
                space_before=20,
                space_after=20,
                line_spacing=240,
            )
            tc_pr = (
                "<w:tcPr>"
                f'<w:tcW w:w="{col_dxa[col_i]}" w:type="dxa"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="{bg}"/>'
                '<w:vAlign w:val="center"/>'
                "</w:tcPr>"
            )
            tc_list.append(f"<w:tc>{tc_pr}{p_cell}</w:tc>")

        tr_xml_list.append(f"<w:tr>{tr_pr}{''.join(tc_list)}</w:tr>")

    spacer_after = _make_paragraph_xml("", space_before=0, space_after=90)
    return f"<w:tbl>{tbl_pr}{tbl_grid}{''.join(tr_xml_list)}</w:tbl>{spacer_after}"


def _build_cover_banner_xml() -> str:
    """Create a crisp executive title banner table at the top of Page 1."""
    title_runs = _make_run_xml(
        "Complete Machine Learning Pipeline — In-Depth Project Study & Mastery Guide",
        bold=True,
        color="FFFFFF",
        size_pt=17.5,
    )
    sub_runs = _make_run_xml(
        "Online Shopping Purchase Intention Prediction and Customer Behaviour Analysis Using Machine Learning",
        bold=True,
        color="BFDBFE",
        size_pt=11.5,
    )
    meta_runs = _make_run_xml(
        "Course: ECSCI24302 – Machine Learning Essentials (Project-Based Learning)   |   "
        "Aligned Stage-by-Stage (Stages 1–19, Sec 15 & Sec 19) with MLE_PBL_Project_Instructions.pdf",
        italic=True,
        color="E2E8F0",
        size_pt=9.6,
    )
    p1 = _make_paragraph_xml(title_runs, space_before=40, space_after=60, line_spacing=260)
    p2 = _make_paragraph_xml(sub_runs, space_before=0, space_after=60, line_spacing=250)
    p3 = _make_paragraph_xml(meta_runs, space_before=0, space_after=40, line_spacing=240)

    tbl = (
        "<w:tbl>"
        "<w:tblPr>"
        '<w:tblW w:w="10080" w:type="dxa"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>'
        '<w:left w:val="single" w:sz="24" w:space="0" w:color="2563EB"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>'
        '<w:right w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>'
        "</w:tblBorders>"
        "<w:tblCellMar>"
        '<w:top w:w="180" w:type="dxa"/>'
        '<w:left w:w="220" w:type="dxa"/>'
        '<w:bottom w:w="180" w:type="dxa"/>'
        '<w:right w:w="220" w:type="dxa"/>'
        "</w:tblCellMar>"
        "</w:tblPr>"
        "<w:tblGrid><w:gridCol w:w=\"10080\"/></w:tblGrid>"
        "<w:tr><w:tc>"
        '<w:tcPr><w:tcW w:w="10080" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="0F172A"/></w:tcPr>'
        f"{p1}{p2}{p3}"
        "</w:tc></w:tr>"
        "</w:tbl>"
    )
    return tbl + _make_paragraph_xml("", space_before=0, space_after=100)


def _convert_markdown_to_body_xml(md_text: str, img_reg: ImageRegistry) -> str:
    """Convert the full Markdown study guide into WordprocessingML body elements."""
    lines = md_text.splitlines()
    n = len(lines)
    i = 0
    body_parts: List[str] = [_build_cover_banner_xml()]

    # Stage -> optional embedded project figure right after that section's content/heading
    stage_figures: Dict[str, Tuple[Path, str]] = {
        "## Stage 5: Exploratory Data Analysis (EDA)": (
            FIGURES_DIR / "01_target_distribution.png",
            "Figure 2: Balanced Target Distribution across 11,000 Unique Shoppers (50.85% High vs. 49.15% Low).",
        ),
        "## Stage 14: Model Evaluation": (
            FIGURES_DIR / "18_roc_curves_comparison.png",
            "Figure 3: Out-of-Sample ROC Curve Comparison on the 1,000-Customer Untouched Test Set (Selected Logistic Regression AUC = 0.8516).",
        ),
        "## Stage 15: Model Comparison": (
            FIGURES_DIR / "16_model_comparison_metrics.png",
            "Figure 4: Cross-Validation and Untouched Test Performance Comparison Across All 7 Model Configurations.",
        ),
        "## Stage 17: Model Interpretation": (
            FIGURES_DIR / "19_feature_importance_comparison.png",
            "Figure 5: Multi-Method Feature Importance Consensus (Standardized Logistic Coefficients, Random Forest Gini & Permutation Drop).",
        ),
        "## Stage 18: Final Prediction / Demonstration": (
            FIGURES_DIR / "24_demo_five_pillar_profile.png",
            "Figure 6: Live Web Application 5-Pillar Behavioural Intention Bar Graph (0–10 Scale vs. Typical Shopper).",
        ),
    }

    pending_stage_fig: Optional[Tuple[Path, str]] = None

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Skip top H1 title & metadata lines already rendered in the cover banner
        if i < 8 and (
            stripped.startswith("# Complete Machine Learning Pipeline")
            or stripped.startswith("**Course:**")
            or stripped.startswith("**Project Title:**")
            or stripped.startswith("**Reference Standard:**")
        ):
            i += 1
            continue

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", stripped):
            if pending_stage_fig is not None:
                fig_path, fig_cap = pending_stage_fig
                body_parts.append(
                    img_reg.register_and_make_paragraph(fig_path, fig_cap, max_width_in=6.3, max_height_in=3.4)
                )
                pending_stage_fig = None
            i += 1
            continue

        # Fenced code block (```mermaid or ```text)
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            code_lines: List[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```

            if lang == "mermaid":
                body_parts.append(
                    img_reg.register_and_make_paragraph(
                        FLOWCHART_FIG_PATH,
                        "Figure 1: Complete 19-Stage Leakage-Free Machine Learning Pipeline Architecture.",
                        max_width_in=6.6,
                        max_height_in=4.8,
                    )
                )
            else:
                for c_idx, c_line in enumerate(code_lines):
                    runs = _make_run_xml(
                        c_line if c_line else " ",
                        code=True,
                        color="0F172A",
                        size_pt=9.2,
                    )
                    body_parts.append(
                        _make_paragraph_xml(
                            runs,
                            space_before=60 if c_idx == 0 else 0,
                            space_after=80 if c_idx == len(code_lines) - 1 else 15,
                            line_spacing=240,
                            left_indent=220,
                            fill_hex="F1F5F9",
                            left_border_hex="64748B",
                        )
                    )
            continue

        # Display math block $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_raw = stripped[2:-2]
                i += 1
            else:
                math_chunks: List[str] = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_chunks.append(lines[i].strip())
                    i += 1
                if i < n:
                    math_chunks.append(lines[i].strip()[:-2])
                    i += 1
                math_raw = " ".join(math_chunks)

            readable_formula = _clean_latex_to_readable(math_raw)
            runs = _make_run_xml(
                readable_formula,
                bold=True,
                color="1E3A8A",
                size_pt=10.2,
                font_name="Consolas",
            )
            body_parts.append(
                _make_paragraph_xml(
                    runs,
                    space_before=70,
                    space_after=90,
                    line_spacing=250,
                    left_indent=280,
                    fill_hex="EFF6FF",
                    left_border_hex="2563EB",
                )
            )
            continue

        # Markdown pipe table
        if stripped.startswith("|") and (i + 1 < n) and lines[i + 1].strip().startswith("|"):
            tbl_lines: List[str] = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            body_parts.append(_parse_markdown_table(tbl_lines))
            continue

        # Blockquote > ...
        if stripped.startswith(">"):
            quote_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_clean = re.sub(r"^>\s?", "", lines[i].strip())
                if q_clean:
                    quote_lines.append(q_clean)
                i += 1
            for q_idx, ql in enumerate(quote_lines):
                runs = _render_inline_runs(ql, base_color="1E3A8A", base_size_pt=10.0)
                body_parts.append(
                    _make_paragraph_xml(
                        runs,
                        space_before=70 if q_idx == 0 else 20,
                        space_after=90 if q_idx == len(quote_lines) - 1 else 30,
                        line_spacing=255,
                        left_indent=240,
                        fill_hex="EFF6FF",
                        left_border_hex="2563EB",
                    )
                )
            continue

        # Headings (## and ###)
        if stripped.startswith("## "):
            if pending_stage_fig is not None:
                fig_path, fig_cap = pending_stage_fig
                body_parts.append(
                    img_reg.register_and_make_paragraph(fig_path, fig_cap, max_width_in=6.3, max_height_in=3.4)
                )
                pending_stage_fig = None

            for key_prefix, fig_info in stage_figures.items():
                if stripped.startswith(key_prefix):
                    pending_stage_fig = fig_info
                    break

            h2_text = stripped[3:].strip()
            runs = _render_inline_runs(
                h2_text, base_color="1E3A8A", base_size_pt=14.0, force_bold=True
            )
            body_parts.append(
                _make_paragraph_xml(
                    runs,
                    style="Heading1",
                    keep_next=True,
                    space_before=240,
                    space_after=100,
                    line_spacing=260,
                    bottom_border_hex="93C5FD",
                )
            )
            i += 1
            continue

        if stripped.startswith("### "):
            h3_text = stripped[4:].strip()
            runs = _render_inline_runs(
                h3_text, base_color="0F172A", base_size_pt=11.8, force_bold=True
            )
            body_parts.append(
                _make_paragraph_xml(
                    runs,
                    style="Heading2",
                    keep_next=True,
                    space_before=160,
                    space_after=70,
                    line_spacing=255,
                )
            )
            i += 1
            continue

        # Numbered list item (e.g., "1. ..." or "   1. ...")
        num_match = re.match(r"^(\s*)(\d+\.)\s+(.*)$", line)
        if num_match:
            indent_spaces = len(num_match.group(1))
            num_label = num_match.group(2)
            item_text = num_match.group(3).strip()
            prefix_run = _make_run_xml(
                f"{num_label} ", bold=True, color="1E3A8A", size_pt=10.5
            )
            content_runs = _render_inline_runs(item_text, base_color="1E293B", base_size_pt=10.5)
            base_left = 360 if indent_spaces < 2 else 680
            body_parts.append(
                _make_paragraph_xml(
                    prefix_run + content_runs,
                    space_before=30,
                    space_after=65,
                    line_spacing=262,
                    left_indent=base_left,
                    hanging_indent=240,
                )
            )
            i += 1
            continue

        # Bullet list item (- ... or * ... or • ...)
        bul_match = re.match(r"^(\s*)[-*•]\s+(.*)$", line)
        if bul_match:
            indent_spaces = len(bul_match.group(1))
            item_text = bul_match.group(2).strip()
            is_sub = indent_spaces >= 2
            bullet_char = "▪  " if is_sub else "•  "
            bullet_color = "475569" if is_sub else "2563EB"
            prefix_run = _make_run_xml(
                bullet_char, bold=True, color=bullet_color, size_pt=10.2
            )
            content_runs = _render_inline_runs(
                item_text,
                base_color="1E293B",
                base_size_pt=10.2 if is_sub else 10.5,
            )
            left_ind = 680 if is_sub else 360
            body_parts.append(
                _make_paragraph_xml(
                    prefix_run + content_runs,
                    space_before=20,
                    space_after=55,
                    line_spacing=260,
                    left_indent=left_ind,
                    hanging_indent=200,
                )
            )
            i += 1
            continue

        # Standard paragraph
        runs = _render_inline_runs(stripped, base_color="1E293B", base_size_pt=10.5)
        body_parts.append(
            _make_paragraph_xml(
                runs,
                space_before=20,
                space_after=100,
                line_spacing=268,
            )
        )
        i += 1

    if pending_stage_fig is not None:
        fig_path, fig_cap = pending_stage_fig
        body_parts.append(
            img_reg.register_and_make_paragraph(fig_path, fig_cap, max_width_in=6.3, max_height_in=3.4)
        )

    return "".join(body_parts)


def build_pipeline_docx(
    md_path: Path = MD_SOURCE_PATH,
    docx_path: Path = DOCX_OUTPUT_PATH,
) -> Path:
    """Generate the complete Microsoft Word (.docx) study & mastery document."""
    _generate_pipeline_flowchart_png(FLOWCHART_FIG_PATH)
    md_text = md_path.read_text(encoding="utf-8")

    img_reg = ImageRegistry()
    body_xml = _convert_markdown_to_body_xml(md_text, img_reg)

    sect_pr = (
        "<w:sectPr>"
        '<w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" '
        'w:header="540" w:footer="540" w:gutter="0"/>'
        "</w:sectPr>"
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f"<w:body>{body_xml}{sect_pr}</w:body>"
        "</w:document>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:docDefaults>"
        "<w:rPrDefault><w:rPr>"
        '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
        '<w:color w:val="1E293B"/>'
        '<w:sz w:val="21"/><w:szCs w:val="21"/>'
        "</w:rPr></w:rPrDefault>"
        "<w:pPrDefault><w:pPr>"
        '<w:spacing w:after="100" w:line="268" w:lineRule="auto"/>'
        "</w:pPr></w:pPrDefault>"
        "</w:docDefaults>"
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:qFormat/>'
        "</w:style>"
        '<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
        "<w:pPr><w:keepNext/><w:spacing w:before=\"240\" w:after=\"100\"/></w:pPr>"
        "<w:rPr><w:b/><w:color w:val=\"1E3A8A\"/><w:sz w:val=\"28\"/><w:szCs w:val=\"28\"/></w:rPr>"
        "</w:style>"
        '<w:style w:type="paragraph" w:styleId="Heading2">'
        '<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
        "<w:pPr><w:keepNext/><w:spacing w:before=\"160\" w:after=\"70\"/></w:pPr>"
        "<w:rPr><w:b/><w:color w:val=\"0F172A\"/><w:sz w:val=\"24\"/><w:szCs w:val=\"24\"/></w:rPr>"
        "</w:style>"
        "</w:styles>"
    )

    settings_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:zoom w:percent="100"/>'
        "</w:settings>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/settings.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
        "</Types>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    doc_rels_items = [
        '<Relationship Id="rIdStyles" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>',
        '<Relationship Id="rIdSettings" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" '
        'Target="settings.xml"/>',
    ]
    for r_id, media_name, _ in img_reg.items:
        doc_rels_items.append(
            f'<Relationship Id="{r_id}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="{media_name}"/>'
        )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(doc_rels_items)}"
        "</Relationships>"
    )

    # Verify every OOXML part is strictly well-formed XML before archiving
    for part_name, xml_str in [
        ("[Content_Types].xml", content_types_xml),
        ("_rels/.rels", root_rels_xml),
        ("word/_rels/document.xml.rels", doc_rels_xml),
        ("word/document.xml", document_xml),
        ("word/styles.xml", styles_xml),
        ("word/settings.xml", settings_xml),
    ]:
        ET.fromstring(xml_str.encode("utf-8"))

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/settings.xml", settings_xml)
        for _, media_name, src_img_path in img_reg.items:
            zf.write(src_img_path, f"word/{media_name}")

    print(f"Word document saved to: {docx_path} ({docx_path.stat().st_size:,} bytes)")
    return docx_path


if __name__ == "__main__":
    build_pipeline_docx()
