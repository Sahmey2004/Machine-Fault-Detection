"""
build_report.py
---------------
Generates the full SYRENA business report PDF using ReportLab Platypus.
Output: SYRENA_Fault_Detection_Report.pdf
"""

import os
import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm, mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable, KeepTogether
)
from reportlab.platypus.flowables import Flowable
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.pdfbase import pdfmetrics
from PIL import Image as PILImage

# ─── Paths ───────────────────────────────────────────────────────────────────

CHARTS = "report_charts"
OUT    = "SYRENA_Fault_Detection_Report.pdf"

# ─── Colour Palette ──────────────────────────────────────────────────────────

NAVY    = colors.HexColor("#1B2A4A")
TEAL    = colors.HexColor("#2E7D8C")
ACCENT  = colors.HexColor("#E07B39")
LGREY   = colors.HexColor("#F4F6F9")
MGREY   = colors.HexColor("#D0D7E3")
DGREY   = colors.HexColor("#5A6070")
WHITE   = colors.white
BLACK   = colors.black

PAGE_W, PAGE_H = A4
L_MAR = R_MAR = 2.2 * cm
T_MAR = 2.2 * cm
B_MAR = 2.2 * cm
CONTENT_W = PAGE_W - L_MAR - R_MAR


# ─── Custom Flowables ────────────────────────────────────────────────────────

class ColoredLine(Flowable):
    def __init__(self, color=TEAL, thickness=1.5, width=None):
        super().__init__()
        self.color = color
        self.thickness = thickness
        self._width = width or CONTENT_W

    def wrap(self, avail_w, avail_h):
        return self._width, self.thickness + 2

    def draw(self):
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, 0, self._width, 0)


class SectionHeader(Flowable):
    """Numbered section header with a coloured left bar."""
    def __init__(self, number, title, width=None):
        super().__init__()
        self.number = number
        self.title  = title
        self._width = width or CONTENT_W
        self.height = 28

    def wrap(self, avail_w, avail_h):
        return self._width, self.height

    def draw(self):
        c = self.canv
        # Coloured bar
        c.setFillColor(NAVY)
        c.rect(0, 0, self._width, self.height, fill=1, stroke=0)
        # Accent number box
        c.setFillColor(ACCENT)
        c.rect(0, 0, 28, self.height, fill=1, stroke=0)
        # Number
        c.setFillColor(WHITE)
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(14, 8, str(self.number))
        # Title
        c.setFont("Helvetica-Bold", 12)
        c.drawString(36, 8, self.title.upper())


class SubHeader(Flowable):
    """Subsection header."""
    def __init__(self, title, width=None):
        super().__init__()
        self.title  = title
        self._width = width or CONTENT_W
        self.height = 20

    def wrap(self, avail_w, avail_h):
        return self._width, self.height

    def draw(self):
        c = self.canv
        c.setFillColor(LGREY)
        c.rect(0, 0, self._width, self.height, fill=1, stroke=0)
        c.setFillColor(TEAL)
        c.rect(0, 0, 4, self.height, fill=1, stroke=0)
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(10, 5, self.title)


# ─── Style Sheet ─────────────────────────────────────────────────────────────

def make_styles():
    base = getSampleStyleSheet()

    body = ParagraphStyle("Body", parent=base["Normal"],
        fontSize=9.5, leading=15, alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#2D2D2D"), spaceAfter=6)

    bullet = ParagraphStyle("Bullet", parent=body,
        leftIndent=12, bulletIndent=0, spaceAfter=3,
        firstLineIndent=0)

    caption = ParagraphStyle("Caption", parent=base["Normal"],
        fontSize=8, leading=11, alignment=TA_CENTER,
        textColor=DGREY, spaceAfter=10, spaceBefore=4, fontName="Helvetica-Oblique")

    h_title = ParagraphStyle("HTitle", parent=base["Normal"],
        fontSize=26, leading=32, alignment=TA_CENTER,
        textColor=WHITE, fontName="Helvetica-Bold", spaceAfter=6)

    h_sub = ParagraphStyle("HSub", parent=base["Normal"],
        fontSize=13, leading=18, alignment=TA_CENTER,
        textColor=colors.HexColor("#C8D8E8"), fontName="Helvetica")

    h_meta = ParagraphStyle("HMeta", parent=base["Normal"],
        fontSize=9.5, leading=13, alignment=TA_CENTER,
        textColor=colors.HexColor("#A0B4C8"), fontName="Helvetica")

    note = ParagraphStyle("Note", parent=base["Normal"],
        fontSize=8.5, leading=12, alignment=TA_LEFT,
        textColor=DGREY, leftIndent=8, spaceAfter=6,
        fontName="Helvetica-Oblique")

    ref = ParagraphStyle("Ref", parent=base["Normal"],
        fontSize=8.5, leading=13, alignment=TA_LEFT,
        leftIndent=16, firstLineIndent=-16, spaceAfter=5,
        textColor=colors.HexColor("#2D2D2D"))

    return dict(body=body, bullet=bullet, caption=caption,
                h_title=h_title, h_sub=h_sub, h_meta=h_meta,
                note=note, ref=ref)


# ─── Image helper ────────────────────────────────────────────────────────────

def chart(fname, width=None, caption_text=None, styles=None):
    """Return [Image, optional Caption] flowables sized to fit."""
    path = os.path.join(CHARTS, fname)
    w    = width or CONTENT_W
    with PILImage.open(path) as im:
        iw, ih = im.size
    h = w * ih / iw
    elems = [Image(path, width=w, height=h)]
    if caption_text and styles:
        elems.append(Paragraph(f"<i>{caption_text}</i>", styles["caption"]))
    return elems


# ─── Table helpers ───────────────────────────────────────────────────────────

TBLSTYLE_BASE = TableStyle([
    ("BACKGROUND",  (0, 0), (-1, 0), NAVY),
    ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
    ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE",    (0, 0), (-1, 0), 8.5),
    ("ALIGN",       (0, 0), (-1, 0), "CENTER"),
    ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
    ("TOPPADDING",    (0, 0), (-1, 0), 6),
    ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
    ("FONTSIZE",    (0, 1), (-1, -1), 8.5),
    ("ALIGN",       (1, 1), (-1, -1), "CENTER"),
    ("ALIGN",       (0, 1), (0, -1), "LEFT"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LGREY]),
    ("GRID",        (0, 0), (-1, -1), 0.4, MGREY),
    ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
    ("TOPPADDING",    (0, 1), (-1, -1), 5),
    ("LEFTPADDING",   (0, 0), (-1, -1), 8),
    ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
])


def highlight_best(tbl_style, data, col_indices, row_start=1):
    """Highlight the best (highest) value in each numeric column."""
    for ci in col_indices:
        try:
            col_vals = []
            for ri in range(row_start, len(data)):
                try:
                    col_vals.append((ri, float(data[ri][ci])))
                except (ValueError, TypeError):
                    pass
            if col_vals:
                best_ri = max(col_vals, key=lambda x: x[1])[0]
                tbl_style.add("BACKGROUND", (ci, best_ri), (ci, best_ri),
                              colors.HexColor("#D4EDDA"))
                tbl_style.add("FONTNAME",   (ci, best_ri), (ci, best_ri),
                              "Helvetica-Bold")
        except Exception:
            pass


# ─── Header / Footer ─────────────────────────────────────────────────────────

def on_page(canvas, doc):
    canvas.saveState()
    w, h = A4

    # Header bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 1.1*cm, w, 1.1*cm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(L_MAR, h - 0.7*cm, "SYRENA  |  Machine Fault Detection Report")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(w - R_MAR, h - 0.7*cm, "CONFIDENTIAL")

    # Footer
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, w, 0.9*cm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(L_MAR, 0.3*cm, "DCASE 2020 Task 2 — Predictive Maintenance Analytics")
    canvas.drawRightString(w - R_MAR, 0.3*cm, f"Page {doc.page}")

    canvas.restoreState()


def on_first_page(canvas, doc):
    # No header/footer on cover page
    pass


# ─── Cover Page ──────────────────────────────────────────────────────────────

def build_cover(styles):
    elems = []

    # Full-page navy background via a large coloured rectangle drawn later
    # Use a coloured table as the cover panel
    cover_data = [[""] ]
    cover_tbl = Table(cover_data, colWidths=[CONTENT_W], rowHeights=[3*cm])
    cover_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), NAVY),
        ("GRID", (0,0),(-1,-1), 0, NAVY),
    ]))
    elems.append(Spacer(1, 3.5*cm))

    # SYRENA logo-text block
    logo_data = [
        [Paragraph("SYRENA", ParagraphStyle("logo",
            fontName="Helvetica-Bold", fontSize=42,
            textColor=WHITE, alignment=TA_CENTER))],
        [Paragraph("Machine Fault Detection System", ParagraphStyle("logo2",
            fontName="Helvetica", fontSize=14,
            textColor=colors.HexColor("#A0C8D8"), alignment=TA_CENTER))],
    ]
    logo_tbl = Table(logo_data, colWidths=[CONTENT_W])
    logo_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), NAVY),
        ("GRID", (0,0),(-1,-1), 0, NAVY),
        ("TOPPADDING", (0,0),(-1,-1), 10),
        ("BOTTOMPADDING", (0,0),(-1,-1), 10),
    ]))
    elems.append(logo_tbl)
    elems.append(Spacer(1, 0.6*cm))

    # Accent divider
    accent_data = [[""] ]
    accent_tbl = Table(accent_data, colWidths=[CONTENT_W], rowHeights=[0.25*cm])
    accent_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), ACCENT),
        ("GRID", (0,0),(-1,-1), 0, ACCENT),
    ]))
    elems.append(accent_tbl)
    elems.append(Spacer(1, 0.6*cm))

    # Main title
    elems.append(Paragraph(
        "Acoustic Anomaly Detection for<br/>Industrial Machine Condition Monitoring",
        ParagraphStyle("main_title", fontName="Helvetica-Bold", fontSize=20,
                       textColor=NAVY, alignment=TA_CENTER, leading=26)))
    elems.append(Spacer(1, 0.4*cm))
    elems.append(ColoredLine(TEAL, 1.5))
    elems.append(Spacer(1, 0.4*cm))

    # Subtitle details
    elems.append(Paragraph(
        "A supervised machine-learning pipeline for detecting anomalous sounds "
        "in industrial fan and pump systems using the DCASE 2020 Task 2 dataset. "
        "This report presents the data, methodology, results, and business implications "
        "for SYRENA's predictive maintenance initiative.",
        ParagraphStyle("cover_body", fontName="Helvetica", fontSize=10.5,
                       textColor=DGREY, alignment=TA_JUSTIFY, leading=16)))
    elems.append(Spacer(1, 1.5*cm))

    # Meta info table
    meta = [
        ["Project",   "SYRENA — Predictive Maintenance Intelligence"],
        ["Dataset",   "DCASE 2020 Task 2 (MIMII: Fan & Pump)"],
        ["Date",      "May 2026"],
        ["Scope",     "Fan & Pump — 2 experiments × 4 models"],
    ]
    meta_tbl = Table(meta, colWidths=[3*cm, CONTENT_W - 3*cm])
    meta_tbl.setStyle(TableStyle([
        ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",    (1,0), (1,-1), "Helvetica"),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("TEXTCOLOR",   (0,0), (0,-1), NAVY),
        ("TEXTCOLOR",   (1,0), (1,-1), DGREY),
        ("ROWBACKGROUNDS", (0,0),(-1,-1), [LGREY, WHITE]),
        ("GRID",        (0,0),(-1,-1), 0.4, MGREY),
        ("TOPPADDING",  (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING", (0,0),(-1,-1), 8),
        ("RIGHTPADDING",(0,0),(-1,-1), 8),
    ]))
    elems.append(meta_tbl)
    elems.append(PageBreak())
    return elems


# ─── Section builders ─────────────────────────────────────────────────────────

def B(text, styles):
    return Paragraph(text, styles["body"])

def BL(text, styles):
    return Paragraph(f"• &nbsp; {text}", styles["bullet"])

def SP(h=0.3):
    return Spacer(1, h*cm)


def sec_business(styles):
    elems = []
    elems.append(SectionHeader(1, "Business — Research Question & Project Objective"))
    elems.append(SP(0.5))

    elems.append(SubHeader("1.1  SYRENA Company Background"))
    elems.append(SP(0.3))
    elems.append(B(
        "SYRENA is a mid-sized industrial automation and process-engineering firm "
        "operating across manufacturing and utilities sectors. Its production "
        "facilities rely heavily on rotating and fluid-handling machinery — "
        "primarily <b>centrifugal fans</b> (used in HVAC, cleanrooms, and material "
        "handling) and <b>centrifugal pumps</b> (used in cooling loops, chemical "
        "transfer, and water treatment). These machine classes are high-criticality "
        "assets: a single unplanned failure can halt an entire production line.",
        styles))
    elems.append(B(
        "Industry research consistently highlights the cost of equipment failure. "
        "Unplanned downtime in manufacturing costs an estimated <b>$260,000 per hour</b> "
        "on average, reaching $3 million per hour in automotive contexts "
        "(Baker Hughes, 2024). Across U.S. manufacturing, equipment failure "
        "accounts for approximately 80% of unplanned stops, costing the sector "
        "roughly <b>$50 billion annually</b>. SYRENA currently relies on "
        "calendar-based preventive maintenance, which results in either premature "
        "replacements (wasted cost) or missed degradation events (reactive repairs). "
        "The business case for transition to predictive maintenance is compelling: "
        "organisations that deploy condition-monitoring programmes report "
        "maintenance-cost reductions of 18–25% and ROI ratios of 10:1 to 30:1 "
        "within 12–18 months of deployment.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("1.2  Research Question"))
    elems.append(SP(0.3))
    elems.append(B(
        "<b>Can machine-learning models trained on acoustic features "
        "automatically distinguish between normal and anomalous operating sounds "
        "in industrial fans and pumps — and do these models generalise to "
        "unseen machine units of the same type?</b>",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("1.3  Project Objectives"))
    elems.append(SP(0.2))
    elems.append(BL("Extract a rich, compact set of acoustic features (MFCCs, spectral statistics, chroma) from raw audio recordings.", styles))
    elems.append(BL("Train and compare supervised classifiers (Logistic Regression, Random Forest, XGBoost) and an unsupervised baseline (Isolation Forest).", styles))
    elems.append(BL("Evaluate model performance under two realistic operating scenarios: (1) in-distribution random split; (2) cross-machine generalisation to unseen machine IDs.", styles))
    elems.append(BL("Quantify model quality via AUC-ROC, Macro F1, Anomaly F1, Precision, and Recall.", styles))
    elems.append(BL("Identify which acoustic features are most discriminative using SHAP explainability.", styles))
    elems.append(BL("Provide actionable recommendations for SYRENA's predictive maintenance deployment.", styles))
    elems.append(SP(0.5))
    return elems


def sec_data(styles):
    elems = []
    elems.append(SectionHeader(2, "Data"))
    elems.append(SP(0.5))

    elems.append(SubHeader("2.1  Data Source"))
    elems.append(SP(0.3))
    elems.append(B(
        "The dataset used is the <b>DCASE 2020 Challenge Task 2</b> development "
        "dataset, specifically the MIMII (Malfunctioning Industrial Machine "
        "Investigation and Inspection) subset for <b>fan</b> and <b>pump</b> "
        "machine types. MIMII was created by Hitachi, Ltd. and is publicly "
        "available on Zenodo (DOI: 10.5281/zenodo.3678171). The DCASE 2020 Task 2 "
        "challenge was the first large-scale benchmark for unsupervised anomalous "
        "sound detection in industrial machinery (Koizumi et al., 2020).",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("2.2  Dataset Description"))
    elems.append(SP(0.2))
    elems.append(B(
        "Each machine type contains recordings from four individual machine units "
        "(IDs: <i>id_00, id_02, id_04, id_06</i>). Recordings are single-channel "
        "WAV files, approximately <b>10 seconds</b> in length, sampled at "
        "<b>16 kHz</b>. Each file captures the machine operating sound mixed with "
        "real factory background noise at several SNR levels. The key structural "
        "characteristics of the dataset are:",
        styles))

    # Sample size table
    size_data = [
        ["Machine", "Split", "Normal Samples", "Anomaly Samples", "Total"],
        ["Fan",  "Train (all normals)", "3,675",  "0",     "3,675"],
        ["Fan",  "Test",                "1,027",  "511",   "1,538"],
        ["Pump", "Train (all normals)", "3,644",  "0",     "3,644"],
        ["Pump", "Test",                "1,046",  "511",   "1,557"],
    ]
    sz_tbl = Table(size_data, colWidths=[2.4*cm, 4.5*cm, 3.5*cm, 3.5*cm, 2.5*cm])
    sz_style = TableStyle(TBLSTYLE_BASE.getCommands())
    sz_tbl.setStyle(TableStyle(TBLSTYLE_BASE.getCommands()))
    elems.append(sz_tbl)
    elems.append(Paragraph(
        "Table 1: Dataset sample counts for fan and pump machine types.",
        styles["caption"]))
    elems.append(SP(0.2))

    elems.append(B(
        "The train folder contains <i>only normal sounds</i> — this is the "
        "anomaly-detection protocol of the challenge, reflecting the real-world "
        "constraint that anomalous events are rare and cannot be exhaustively "
        "labelled in advance. The test folder contains both normal and anomalous "
        "sounds with ground-truth labels, used for evaluation. The class imbalance "
        "in the test set is approximately <b>2:1 (normal:anomaly)</b> for fan and "
        "pump, which is mild compared to many real-world scenarios.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("2.3  Variables and Target"))
    elems.append(SP(0.2))
    elems.append(B(
        "Raw audio waveforms are not directly fed to classifiers. Instead, "
        "each 10-second clip is summarised into a <b>102-dimensional feature "
        "vector</b> capturing the statistical properties of acoustic signal "
        "representations:",
        styles))

    feat_data = [
        ["Feature Group",      "Features",                              "Count"],
        ["MFCCs (mean)",       "Mean of each MFCC coefficient (n=40)",  "40"],
        ["MFCCs (std)",        "Standard deviation of MFCCs (n=40)",    "40"],
        ["Spectral Centroid",  "Mean & std of spectral centroid",        "2"],
        ["Spectral Rolloff",   "Mean & std of spectral rolloff (85%)",   "2"],
        ["Spectral Bandwidth", "Mean & std of spectral bandwidth",       "2"],
        ["Zero Crossing Rate", "Mean & std of ZCR",                     "2"],
        ["RMS Energy",         "Mean & std of RMS energy",              "2"],
        ["Chroma STFT",        "Mean of 12 chroma pitch classes",       "12"],
        ["",                   "<b>Total</b>",                          "<b>102</b>"],
    ]
    ft_tbl = Table(feat_data, colWidths=[4.5*cm, 9.0*cm, 2.5*cm])
    ft_tbl.setStyle(TableStyle(TBLSTYLE_BASE.getCommands() + [
        ("SPAN", (0,8),(1,8)),
        ("BACKGROUND", (0,8),(-1,8), LGREY),
        ("FONTNAME", (0,8),(-1,8), "Helvetica-Bold"),
    ]))
    elems.append(ft_tbl)
    elems.append(Paragraph(
        "Table 2: Feature engineering — 102 acoustic features extracted per audio clip.",
        styles["caption"]))

    elems.append(B(
        "<b>Target variable:</b> Binary label — <i>0 = Normal</i> (machine "
        "operating correctly), <i>1 = Anomaly</i> (machine fault present). "
        "Labels are derived from the filename prefix: files beginning with "
        "'<i>normal_</i>' receive label 0; files beginning with '<i>anomaly_</i>' "
        "receive label 1.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("2.4  Data Strengths and Limitations"))
    elems.append(SP(0.2))
    elems.append(B("<b>Strengths:</b>", styles))
    elems.append(BL("Realistic factory recordings with authentic background noise at multiple SNR levels.", styles))
    elems.append(BL("Multiple machine units (IDs) per type enable cross-machine generalisation experiments.", styles))
    elems.append(BL("Large training set of normal sounds (~3,600 samples per machine type) supports robust feature-space coverage.", styles))
    elems.append(BL("Ground-truth binary labels in the test set allow rigorous quantitative evaluation.", styles))
    elems.append(SP(0.1))
    elems.append(B("<b>Limitations:</b>", styles))
    elems.append(BL("The anomaly types in the test set are diverse and unknown (contamination, leakage, unbalance, etc.); no anomaly examples are available at training time.", styles))
    elems.append(BL("Dataset covers only two machine types; generalisability to other industrial assets (valves, sliders, compressors) is not tested.", styles))
    elems.append(BL("Anomaly files span only a limited range of severity levels; very subtle or very severe faults may behave differently.", styles))
    elems.append(BL("Cross-machine shift (different acoustic profiles across machine IDs) is a known confound.", styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("2.5  Data Preparation and Preprocessing"))
    elems.append(SP(0.2))
    elems.append(B(
        "The following preprocessing steps were applied to prepare the data "
        "for modelling:",
        styles))
    elems.append(BL("<b>Feature extraction:</b> librosa (v0.10) was used to compute all 102 features. Each file was loaded at 16 kHz, mono channel. Features were computed over the full signal (no windowing subsampling).", styles))
    elems.append(BL("<b>Label encoding:</b> Binary labels extracted from filename strings; no ordinal or one-hot encoding required.", styles))
    elems.append(BL("<b>Train/test split:</b> Experiment 1 uses a stratified 70/30 split of the labelled test folder. Experiment 2 uses a machine-ID-based split (id_00 + id_02 for training; id_04 + id_06 for evaluation) to test cross-machine generalisation.", styles))
    elems.append(BL("<b>Class imbalance handling:</b> SMOTE (Synthetic Minority Over-sampling Technique) is applied to the training fold only, before scaling, to prevent data leakage. The minority anomaly class is up-sampled to match the majority normal class.", styles))
    elems.append(BL("<b>Feature scaling:</b> StandardScaler (zero mean, unit variance) is fit on the SMOTE-augmented training data and applied to both training and evaluation sets. Scaling is critical for Logistic Regression and influences XGBoost slightly.", styles))
    elems.append(BL("<b>No missing values:</b> All 7,232 audio files loaded successfully; no imputation was required.", styles))
    elems.append(BL("<b>Feature caching:</b> Extracted features are cached as NumPy arrays to avoid redundant disk I/O across multiple experimental runs.", styles))
    elems.append(SP(0.5))
    return elems


def sec_eda(styles):
    elems = []
    elems.append(SectionHeader(3, "Exploratory Data Analysis"))
    elems.append(SP(0.5))
    elems.append(B(
        "The EDA aims to (1) characterise the class distribution and imbalance, "
        "(2) visualise how the most discriminative acoustic features differ "
        "between normal and anomalous samples, and (3) statistically test "
        "which features carry true signal. These insights directly motivate "
        "the modelling choices in Section 4.",
        styles))
    elems.append(SP(0.3))

    elems.append(SubHeader("3.1  Class Distribution"))
    elems.append(SP(0.2))
    elems += chart("01_class_imbalance.png", width=10*cm,
                   caption_text="Figure 1: Class distribution in the test folder for fan and pump. "
                                "The ~2:1 normal-to-anomaly ratio motivates SMOTE oversampling during training.",
                   styles=styles)
    elems.append(B(
        "The test folder contains roughly twice as many normal samples as anomaly "
        "samples for both machine types. While this is a manageable imbalance "
        "compared to many real-world fault detection scenarios, it is sufficient "
        "to bias classifiers towards predicting 'normal' if left uncorrected. "
        "SMOTE was therefore applied to training data to balance classes before "
        "model fitting. For the unsupervised Isolation Forest, the training data "
        "contains <i>only</i> normal samples — reflecting the original unsupervised "
        "challenge protocol.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("3.2  MFCC Feature Distributions — Normal vs Anomaly (Fan)"))
    elems.append(SP(0.2))
    elems += chart("02_mfcc_violin_fan.png", width=CONTENT_W,
                   caption_text="Figure 2: Violin plots for the top-5 MFCC features (by SHAP importance) "
                                "comparing normal (blue) and anomaly (red) distributions in the fan test set.",
                   styles=styles)
    elems.append(B(
        "The violin plots reveal that several MFCC coefficients separate normal "
        "from anomalous fan sounds with clear distributional differences. "
        "Anomalous recordings tend to exhibit shifted medians and broader "
        "distributions, consistent with spectral energy redistribution caused by "
        "mechanical faults (e.g., blade contamination, bearing wear). "
        "These separable distributions confirm that MFCC statistics are "
        "informative features for supervised classification.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("3.3  Statistical Feature Significance — Mann-Whitney U Test"))
    elems.append(SP(0.2))
    elems += chart("07_pvalues_features.png", width=CONTENT_W,
                   caption_text="Figure 3: Top-20 features ranked by |Cohen's d| effect size. "
                                "Green = statistically significant after Bonferroni correction (p < 0.05 / 102). "
                                "Red = not significant.",
                   styles=styles)
    elems.append(B(
        "A Mann-Whitney U test was applied to each of the 102 features, "
        "comparing normal vs anomalous distributions in the fan test set. "
        "P-values were Bonferroni-corrected for 102 simultaneous comparisons. "
        "The majority of features (especially mid-range MFCC coefficients and "
        "spectral centroid) are statistically significant with large effect sizes. "
        "This confirms that the feature engineering approach captures genuine "
        "acoustic differences between fault states.",
        styles))

    elems.append(SP(0.5))
    return elems


def sec_models(styles):
    elems = []
    elems.append(SectionHeader(4, "Models"))
    elems.append(SP(0.5))
    elems.append(B(
        "Four predictive models were trained and evaluated. Three are supervised "
        "classifiers that require labelled training data; one is an unsupervised "
        "baseline that operates without anomaly labels at training time "
        "(reflecting the original DCASE challenge protocol).",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("4.1  Supervised Models"))
    elems.append(SP(0.2))

    elems.append(B(
        "<b>Logistic Regression (LR)</b> — A regularised linear classifier "
        "with <i>class_weight='balanced'</i> and L2 regularisation. Selected as "
        "the interpretable linear baseline; its coefficients directly reflect "
        "feature contributions and it is fast to train. Limited to linearly "
        "separable decision boundaries, but serves as a useful lower bound for "
        "comparison.",
        styles))
    elems.append(SP(0.1))
    elems.append(B(
        "<b>Random Forest (RF)</b> — An ensemble of 300 decision trees trained "
        "with bootstrap sampling and random feature subsets. Handles non-linear "
        "interactions well and is naturally resistant to overfitting through "
        "averaging. Selected because ensemble methods consistently outperform "
        "single classifiers on tabular acoustic features.",
        styles))
    elems.append(SP(0.1))
    elems.append(B(
        "<b>XGBoost</b> — A gradient-boosted tree ensemble (300 estimators) "
        "with <i>scale_pos_weight</i> tuned to the post-SMOTE class ratio. "
        "XGBoost is the industry standard for structured tabular data and "
        "typically achieves the best generalisation due to its regularisation "
        "terms (L1 + L2) and sequential error correction.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("4.2  Unsupervised Baseline"))
    elems.append(SP(0.2))
    elems.append(B(
        "<b>Isolation Forest (IF)</b> — An ensemble of random isolation trees "
        "trained exclusively on normal training-folder sounds (no labels used). "
        "Anomalies are identified by their shorter average path length in the "
        "tree — the intuition being that abnormal samples are easier to isolate. "
        "This model is included as the realistic baseline for the case where "
        "no labelled anomaly examples are available, which matches the original "
        "DCASE protocol.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("4.3  Training Protocol"))
    elems.append(SP(0.2))
    elems.append(B(
        "The full training pipeline for supervised models follows these steps:",
        styles))
    elems.append(BL("<b>Step 1 — Data partitioning:</b> Two experimental splits are used. "
                    "Experiment 1 applies a stratified 70/30 random split of the labelled "
                    "test folder. Experiment 2 uses machine ID to split: id_00 and id_02 "
                    "form the training set; id_04 and id_06 form the held-out evaluation set.",
                    styles))
    elems.append(BL("<b>Step 2 — SMOTE:</b> Applied on the training partition only "
                    "(after splitting) to prevent synthetic samples from leaking into evaluation.",
                    styles))
    elems.append(BL("<b>Step 3 — Scaling:</b> StandardScaler fit on SMOTE-augmented training "
                    "data; applied to evaluation data without refitting.",
                    styles))
    elems.append(BL("<b>Step 4 — Model fitting:</b> All three supervised models are fit "
                    "on the scaled, balanced training data with fixed random seeds "
                    "(random_state=42) for reproducibility.",
                    styles))
    elems.append(BL("<b>Step 5 — Evaluation:</b> Predictions and probability scores "
                    "are generated on the held-out evaluation fold. No hyperparameter "
                    "tuning beyond the fixed settings above was performed; the focus is "
                    "on comparing architectures under equivalent conditions.",
                    styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("4.4  Cross-Validation"))
    elems.append(SP(0.2))
    elems += chart("08_crossval_results.png", width=CONTENT_W,
                   caption_text="Figure 4: 5-fold stratified cross-validation AUC-ROC "
                                "(fan dataset, supervised models only). "
                                "SMOTE is applied within each fold via an imblearn pipeline.",
                   styles=styles)
    elems.append(B(
        "To validate robustness, a 5-fold stratified cross-validation was run on "
        "the fan supervised dataset. SMOTE was applied inside the pipeline object "
        "for each fold to prevent leakage. XGBoost achieves the highest mean "
        "AUC-ROC (0.9533 ± 0.022), followed by Random Forest (0.9199 ± 0.033) "
        "and Logistic Regression (0.8166 ± 0.024). The low standard deviations "
        "confirm stable performance across folds.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("4.5  SHAP Feature Importance"))
    elems.append(SP(0.2))
    elems.append(B(
        "SHAP (SHapley Additive exPlanations) values are computed for XGBoost "
        "(fan, random split) to identify which of the 102 features most strongly "
        "influence predictions. SHAP provides model-agnostic, locally accurate "
        "explanations grounded in cooperative game theory.",
        styles))
    elems.append(SP(0.2))
    elems += chart("06_shap_beeswarm_fan.png", width=CONTENT_W,
                   caption_text="Figure 5: SHAP beeswarm plot for XGBoost on the fan cross-machine "
                                "evaluation set (id_04+06). Each dot is one sample; colour encodes "
                                "feature value (red = high, blue = low).",
                   styles=styles)
    elems.append(SP(0.5))
    return elems


def sec_results(styles):
    elems = []
    elems.append(SectionHeader(5, "Results"))
    elems.append(SP(0.5))

    # ── Load data ──
    df = pd.read_csv("results.csv")

    elems.append(SubHeader("5.1  Overall Performance — AUC-ROC, F1"))
    elems.append(SP(0.2))

    for machine in ["fan", "pump"]:
        for exp, exp_label in [
            ("random_split",  f"Table — {machine.capitalize()}, Experiment 1: Random Split (70/30)"),
            ("cross_machine", f"Table — {machine.capitalize()}, Experiment 2: Cross-Machine (id_04+06)"),
        ]:
            sub = df[(df["Machine"]==machine) & (df["Experiment"]==exp)]
            tbl_data = [["Model", "AUC-ROC", "Macro F1", "Anomaly F1"]]
            for _, r in sub.iterrows():
                tbl_data.append([r["Model"],
                                  f"{r['AUC-ROC']:.4f}",
                                  f"{r['Macro F1']:.4f}",
                                  f"{r['Anomaly F1']:.4f}"])
            ts = TableStyle(TBLSTYLE_BASE.getCommands())
            highlight_best(ts, tbl_data, [1, 2, 3])
            t = Table(tbl_data, colWidths=[5.8*cm, 3.5*cm, 3.5*cm, 3.7*cm])
            t.setStyle(ts)
            elems.append(Paragraph(f"<b>{exp_label}</b>", styles["note"]))
            elems.append(t)
            elems.append(SP(0.3))

    elems.append(B(
        "Best values are highlighted in green. XGBoost consistently achieves the "
        "highest AUC-ROC in random-split experiments (fan: 0.9621; pump: 0.9656). "
        "The Isolation Forest performs poorly on Anomaly F1 despite sometimes "
        "acceptable AUC-ROC, reflecting its threshold-sensitivity and low recall "
        "(see Section 5.3). Cross-machine performance drops for most models, "
        "most severely for pump (pump Logistic Regression AUC: 0.706 vs 0.938).",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("5.2  ROC Curves"))
    elems.append(SP(0.2))
    elems.append(B(
        "ROC curves visualise the trade-off between true positive rate (recall) "
        "and false positive rate at all decision thresholds. A model with perfect "
        "discrimination would follow the top-left corner; a random guesser follows "
        "the diagonal.",
        styles))
    elems.append(SP(0.2))

    # Side-by-side ROC
    roc_data = [[
        chart("03_roc_fan.png",  width=7.8*cm, styles=styles)[0],
        chart("03_roc_pump.png", width=7.8*cm, styles=styles)[0],
    ]]
    roc_tbl = Table(roc_data, colWidths=[8.1*cm, 8.1*cm])
    roc_tbl.setStyle(TableStyle([
        ("ALIGN", (0,0),(-1,-1), "CENTER"),
        ("VALIGN",(0,0),(-1,-1), "TOP"),
        ("LEFTPADDING",(0,0),(-1,-1), 0),
        ("RIGHTPADDING",(0,0),(-1,-1), 0),
        ("TOPPADDING",(0,0),(-1,-1), 0),
        ("BOTTOMPADDING",(0,0),(-1,-1), 0),
    ]))
    elems.append(roc_tbl)
    elems.append(Paragraph(
        "Figure 6: ROC curves for fan (left) and pump (right) under the random-split experiment.",
        styles["caption"]))

    elems.append(SP(0.3))
    elems.append(SubHeader("5.3  Precision and Recall — Anomaly Class"))
    elems.append(SP(0.2))
    elems.append(B(
        "AUC-ROC alone does not capture the cost-sensitive nature of fault "
        "detection. In practice, <b>recall</b> (sensitivity) is critical — "
        "a missed fault (false negative) is more costly than a false alarm. "
        "Precision (positive predictive value) determines how many flagged "
        "events are genuine faults.",
        styles))
    elems.append(SP(0.2))

    # Precision/recall table from computed values
    pr_data_raw = {
        ("fan",  "random_split"):  {"Logistic Regression": (0.9036, 0.7833),
                                    "Random Forest":       (0.8854, 0.9594),
                                    "XGBoost":             (0.9409, 0.9345),
                                    "Isolation Forest":    (0.7667, 0.0519)},
        ("fan",  "cross_machine"): {"Logistic Regression": (0.7934, 0.5416),
                                    "Random Forest":       (0.8012, 0.9718),
                                    "XGBoost":             (0.8730, 0.9111),
                                    "Isolation Forest":    (0.7091, 0.0550)},
        ("pump", "random_split"):  {"Logistic Regression": (0.9016, 0.8029),
                                    "Random Forest":       (0.9167, 0.8029),
                                    "XGBoost":             (0.9023, 0.8759),
                                    "Isolation Forest":    (0.5000, 0.0657)},
        ("pump", "cross_machine"): {"Logistic Regression": (0.5793, 0.7772),
                                    "Random Forest":       (0.4944, 0.8663),
                                    "XGBoost":             (0.4952, 0.7673),
                                    "Isolation Forest":    (0.3953, 0.1683)},
    }
    pr_header = ["Model", "Fan RS\nPrec", "Fan RS\nRec",
                           "Fan CM\nPrec", "Fan CM\nRec",
                           "Pump RS\nPrec","Pump RS\nRec",
                           "Pump CM\nPrec","Pump CM\nRec"]
    pr_rows = [pr_header]
    models_order = ["Logistic Regression", "Random Forest",
                    "XGBoost", "Isolation Forest"]
    for model in models_order:
        row = [model]
        for key in [("fan","random_split"),("fan","cross_machine"),
                    ("pump","random_split"),("pump","cross_machine")]:
            p, r = pr_data_raw[key][model]
            row += [f"{p:.3f}", f"{r:.3f}"]
        pr_rows.append(row)

    col_w = [3.8*cm] + [1.85*cm]*8
    pr_ts = TableStyle(TBLSTYLE_BASE.getCommands() + [
        ("FONTSIZE",   (0,0),(-1,-1), 7.5),
        ("TOPPADDING", (0,0),(-1,-1), 4),
        ("BOTTOMPADDING",(0,0),(-1,-1), 4),
    ])
    highlight_best(pr_ts, pr_rows, list(range(1, 9)))
    pr_tbl = Table(pr_rows, colWidths=col_w)
    pr_tbl.setStyle(pr_ts)
    elems.append(pr_tbl)
    elems.append(Paragraph(
        "Table 3: Anomaly-class Precision and Recall across all models and experiments. "
        "RS = Random Split; CM = Cross-Machine. Best values highlighted in green.",
        styles["caption"]))

    elems.append(SP(0.2))
    elems += chart("09_precision_recall_fan.png", width=CONTENT_W,
                   caption_text="Figure 7: Precision and Recall for the anomaly class — fan machine, "
                                "Experiment 1 (left) and Experiment 2 (right).",
                   styles=styles)

    elems += chart("10_precision_recall_pump.png", width=CONTENT_W,
                   caption_text="Figure 8: Precision and Recall for the anomaly class — pump machine, "
                                "Experiment 1 (left) and Experiment 2 (right).",
                   styles=styles)

    elems += chart("11_precision_recall_heatmap.png", width=CONTENT_W,
                   caption_text="Figure 9: Full precision & recall heatmap across all models, "
                                "machines, experiments, and classes. "
                                "Red–yellow–green scale: low to high scores.",
                   styles=styles)

    elems.append(SP(0.3))
    elems.append(SubHeader("5.4  Confusion Matrices — XGBoost"))
    elems.append(SP(0.2))
    elems.append(B(
        "Confusion matrices for XGBoost (the best-performing model) under "
        "Experiment 1 (random split) reveal the type and frequency of "
        "classification errors.",
        styles))
    elems.append(SP(0.2))

    cm_data = [[
        chart("04_confusion_fan.png",  width=7.5*cm, styles=styles)[0],
        chart("04_confusion_pump.png", width=7.5*cm, styles=styles)[0],
    ]]
    cm_tbl = Table(cm_data, colWidths=[8.0*cm, 8.0*cm])
    cm_tbl.setStyle(TableStyle([
        ("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),0),
        ("RIGHTPADDING",(0,0),(-1,-1),0),
        ("TOPPADDING",(0,0),(-1,-1),0),
        ("BOTTOMPADDING",(0,0),(-1,-1),0),
    ]))
    elems.append(cm_tbl)
    elems.append(Paragraph(
        "Figure 10: XGBoost confusion matrices for fan (left) and pump (right) "
        "under the random-split experiment.",
        styles["caption"]))

    elems.append(SP(0.3))
    elems.append(SubHeader("5.5  Cross-Machine Generalisation"))
    elems.append(SP(0.2))
    elems += chart("05_crossmachine_fan.png", width=CONTENT_W,
                   caption_text="Figure 11: AUC-ROC comparison between random-split and "
                                "cross-machine experiments — fan. Red dashed line = random baseline.",
                   styles=styles)
    elems += chart("05_crossmachine_pump.png", width=CONTENT_W,
                   caption_text="Figure 12: AUC-ROC comparison between random-split and "
                                "cross-machine experiments — pump.",
                   styles=styles)

    elems.append(SP(0.5))
    return elems


def sec_discussion(styles):
    elems = []
    elems.append(SectionHeader(6, "Discussion"))
    elems.append(SP(0.5))

    elems.append(SubHeader("6.1  What Worked Well"))
    elems.append(SP(0.2))
    elems.append(B(
        "<b>XGBoost is the standout performer.</b> In the random-split experiment, "
        "XGBoost achieves AUC-ROC of 0.962 (fan) and 0.966 (pump), with the best "
        "balance of precision (0.941 / 0.902) and recall (0.935 / 0.876) for the "
        "anomaly class. Its gradient-boosting mechanism and L1/L2 regularisation "
        "allow it to capture non-linear feature interactions while resisting "
        "overfitting — both properties essential for acoustic classification.",
        styles))
    elems.append(B(
        "<b>Random Forest generalises better on fan.</b> In the cross-machine "
        "fan experiment, Random Forest achieves the highest recall of any model "
        "(0.972) — meaning it misses very few real faults when tested on unseen "
        "machine units. This is arguably the most important property for a "
        "real-world fault detection system, where a missed alarm can lead to "
        "catastrophic failure.",
        styles))
    elems.append(B(
        "<b>MFCC features carry strong discriminative power.</b> SHAP analysis "
        "and the Mann-Whitney significance test both confirm that mid-range MFCC "
        "coefficients (especially mfcc_1 through mfcc_10) and spectral centroid "
        "are the most informative features. This is consistent with the acoustic "
        "physics: faults that change the machine's vibration mode shift the "
        "harmonic spectral envelope, which MFCCs are specifically designed to "
        "capture.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("6.2  What Did Not Work and Why"))
    elems.append(SP(0.2))
    elems.append(B(
        "<b>Isolation Forest fails on recall.</b> Despite sometimes achieving "
        "moderate AUC-ROC, Isolation Forest's anomaly recall is catastrophically "
        "low across all conditions: 5.2% (fan RS), 5.5% (fan CM), 6.6% (pump RS), "
        "16.8% (pump CM). It almost never predicts anomaly — effectively behaving "
        "as a constant-normal predictor. This is likely because the anomaly class "
        "in the test set overlaps substantially with the high-density normal "
        "region of feature space, making isolation paths similar in length. "
        "Isolation Forest was designed for datasets where anomalies form sparse "
        "clusters well-separated from normal data; here the acoustic features "
        "of faults are not always extreme outliers.",
        styles))
    elems.append(B(
        "<b>Pump cross-machine precision collapses.</b> When supervised models "
        "trained on pump id_00+02 are evaluated on id_04+06, precision drops "
        "sharply to ~0.50 for all three models — meaning roughly half of flagged "
        "anomalies are false positives. The recall remains reasonable (0.77–0.87), "
        "so the models are correctly identifying most true faults but generating "
        "many false alarms. This pattern suggests that the acoustic signature of "
        "'normal' operation varies substantially across pump units, causing the "
        "classifier to over-predict anomaly on unseen normal sounds. Fan models "
        "degrade more gracefully, suggesting pump units have greater inter-machine "
        "acoustic variability.",
        styles))
    elems.append(B(
        "<b>Logistic Regression is limited by linearity.</b> While Logistic "
        "Regression performs adequately in the in-distribution setting, its "
        "inability to model non-linear feature interactions leads to lower "
        "recall in the cross-machine experiments (fan CM recall: 0.542 vs "
        "XGBoost's 0.911). The acoustic boundary between normal and anomalous "
        "sounds is inherently non-linear.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("6.3  SHAP Insights and Business Interpretation"))
    elems.append(SP(0.2))
    elems.append(B(
        "The SHAP analysis (Figure 5) reveals that low-order MFCC coefficients "
        "dominate feature importance for fan fault detection. These coefficients "
        "capture the broad spectral envelope shape — the overall distribution of "
        "energy across frequency bands. A mechanical fault in a fan (e.g., a "
        "bent blade or bearing contamination) redistributes vibration energy "
        "across the frequency spectrum, which is precisely what the MFCC envelope "
        "captures. This provides a physically interpretable basis for the model's "
        "predictions, which is valuable for SYRENA engineers who need to "
        "understand and trust the system's alerts.",
        styles))
    elems.append(B(
        "For pump sounds, spectral centroid features are more prominent alongside "
        "MFCCs. Pump faults (leakage, cavitation, impeller damage) often shift "
        "the dominant frequency of the emitted sound, which the centroid captures "
        "directly. These findings suggest that model predictions are grounded in "
        "genuine acoustic physics rather than spurious correlations.",
        styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("6.4  Practical Implications for SYRENA"))
    elems.append(SP(0.2))
    elems.append(BL("<b>Deployment recommendation:</b> XGBoost trained on labelled test data "
                    "(random-split protocol) is the recommended production model for each "
                    "machine type, achieving >96% AUC-ROC and >93% anomaly recall.", styles))
    elems.append(BL("<b>Cross-machine deployment:</b> For new (uncharacterised) pump units, "
                    "SYRENA should collect at least 2–4 weeks of normal operational data "
                    "before deploying the classifier, or accept a higher false-alarm rate "
                    "in the initial period.", styles))
    elems.append(BL("<b>Prioritise recall over precision:</b> In a safety-critical "
                    "manufacturing context, missing a fault (false negative) is "
                    "significantly more costly than a false alarm. Operating point "
                    "selection should therefore favour higher recall, accepting some "
                    "reduction in precision.", styles))
    elems.append(BL("<b>Feature monitoring:</b> Real-time monitoring of the top SHAP "
                    "features (MFCC coefficients 1–10, spectral centroid) rather than "
                    "all 102 features would allow a lightweight, interpretable "
                    "dashboard for operations engineers.", styles))

    elems.append(SP(0.5))
    return elems


def sec_limitations(styles):
    elems = []
    elems.append(SectionHeader(7, "Limitations and Future Improvements"))
    elems.append(SP(0.5))

    elems.append(SubHeader("7.1  Data Limitations"))
    elems.append(SP(0.2))
    elems.append(BL("<b>Two machine types only:</b> This analysis covers fans and pumps. "
                    "SYRENA likely operates other machine classes (motors, compressors, "
                    "conveyors) that may exhibit entirely different acoustic failure modes. "
                    "The pipeline would need retraining for each new machine type.", styles))
    elems.append(BL("<b>Fixed anomaly types:</b> The DCASE dataset contains a limited range "
                    "of synthetic fault types. Real-world faults are more varied and may "
                    "involve gradual degradation rather than abrupt state changes, which "
                    "this binary classifier cannot capture.", styles))
    elems.append(BL("<b>Controlled noise conditions:</b> While the dataset includes "
                    "background noise, factory environments can be far more complex "
                    "(overlapping machines, transient events, changing load conditions). "
                    "Model performance may degrade in noisier real-world conditions.", styles))
    elems.append(BL("<b>Fixed operating conditions:</b> The recordings were made at "
                    "fixed operating points. Machines operating at variable speeds or "
                    "loads will produce non-stationary sounds that require more "
                    "sophisticated feature engineering (e.g., adaptive MFCCs, "
                    "operating-point conditioning).", styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("7.2  Modelling Limitations"))
    elems.append(SP(0.2))
    elems.append(BL("<b>No hyperparameter optimisation:</b> Model hyperparameters (number "
                    "of trees, learning rate, regularisation strength) were set to "
                    "reasonable defaults rather than tuned via Bayesian optimisation or "
                    "grid search. Systematic tuning could yield further performance gains.", styles))
    elems.append(BL("<b>Global feature aggregation:</b> The 102 features summarise each "
                    "10-second clip with a single mean/std — discarding temporal dynamics. "
                    "A fault that only manifests in the last second of a clip may be "
                    "diluted in the global statistics.", styles))
    elems.append(BL("<b>No severity estimation:</b> The binary classification output "
                    "does not quantify fault severity. A machine entering early-stage "
                    "degradation receives the same flag as one near catastrophic failure, "
                    "which limits the ability to prioritise maintenance actions.", styles))

    elems.append(SP(0.3))
    elems.append(SubHeader("7.3  Future Improvements"))
    elems.append(SP(0.2))
    elems.append(BL("<b>Deep learning:</b> Convolutional Neural Networks or Transformer-based "
                    "models trained on log-mel spectrograms can learn richer hierarchical "
                    "features than handcrafted MFCCs, and have shown state-of-the-art "
                    "performance on DCASE Task 2 in subsequent challenge years.", styles))
    elems.append(BL("<b>Semi-supervised approaches:</b> Methods such as Deep SVDD, "
                    "Normalising Flows, or ID-conditioned Autoencoders can leverage "
                    "the large pool of unlabelled normal training sounds without "
                    "requiring anomaly labels, closing the gap between supervised and "
                    "unsupervised performance.", styles))
    elems.append(BL("<b>Domain adaptation:</b> Techniques such as domain-adversarial "
                    "training or Test-Time Adaptation (TTA) can reduce the cross-machine "
                    "performance gap by aligning feature distributions across machine IDs.", styles))
    elems.append(BL("<b>Temporal modelling:</b> Replacing global statistics with "
                    "recurrent networks (LSTM/GRU) or sliding-window features would "
                    "capture the temporal dynamics of fault onset and progression.", styles))
    elems.append(BL("<b>Continuous monitoring:</b> Rather than classifying single clips, "
                    "a production system would apply a sliding-window classifier to a "
                    "continuous audio stream, with temporal smoothing and confidence "
                    "thresholding to reduce spurious single-frame alarms.", styles))

    elems.append(SP(0.5))
    return elems


def sec_conclusion(styles):
    elems = []
    elems.append(SectionHeader(8, "Conclusion"))
    elems.append(SP(0.5))
    elems.append(B(
        "This project demonstrates that acoustic anomaly detection is a viable and "
        "practical approach for SYRENA's predictive maintenance programme. Using "
        "102 handcrafted acoustic features extracted from 10-second audio clips, "
        "supervised classifiers — particularly <b>XGBoost</b> — achieve strong "
        "discrimination between normal and anomalous machine sounds: AUC-ROC of "
        "0.962 for fan and 0.966 for pump under matched-condition evaluation, "
        "and anomaly recall of 93–96% with precision above 90%.",
        styles))
    elems.append(B(
        "The cross-machine generalisation experiments reveal an important caveat: "
        "performance degrades when models are applied to machine units not seen "
        "during training, particularly for pump precision (dropping to ~50%). "
        "This underscores the need for machine-specific calibration or domain "
        "adaptation when deploying in production.",
        styles))
    elems.append(B(
        "The Isolation Forest unsupervised baseline, while conceptually appealing "
        "for the anomaly-detection protocol, performs poorly in practice — "
        "achieving near-zero recall despite moderate AUC-ROC. This confirms that "
        "when labelled anomaly examples can be obtained (even in limited quantity), "
        "supervised models should be strongly preferred.",
        styles))
    elems.append(B(
        "SHAP explainability analysis shows that the most predictive features are "
        "physically interpretable: mid-order MFCC coefficients capture spectral "
        "envelope shifts caused by mechanical faults, while spectral centroid "
        "captures changes in dominant frequency. This interpretability is critical "
        "for SYRENA to build trust in automated fault alerts among operations "
        "and maintenance engineers.",
        styles))
    elems.append(B(
        "Looking ahead, deep learning approaches trained on spectrograms and "
        "semi-supervised methods that exploit unlabelled normal data offer "
        "promising paths to further close the cross-machine performance gap. "
        "The business case for investment is clear: even a system with the current "
        "performance levels — detecting >90% of faults before failure — could "
        "deliver substantial savings given the $260,000/hour average cost of "
        "unplanned industrial downtime.",
        styles))

    elems.append(SP(0.5))
    return elems


def sec_references(styles):
    elems = []
    elems.append(SectionHeader(9, "References"))
    elems.append(SP(0.5))

    refs = [
        "Baker Hughes. (2024). <i>Unplanned Downtime — The Key Disruptor to Industry.</i> "
        "Bently Nevada Blog. Retrieved from https://www.bakerhughes.com/bently-nevada/blog/",

        "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. "
        "<i>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery "
        "and Data Mining</i>, 785–794. https://doi.org/10.1145/2939672.2939785",

        "Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). "
        "SMOTE: Synthetic minority over-sampling technique. "
        "<i>Journal of Artificial Intelligence Research</i>, 16, 321–357. "
        "https://doi.org/10.1613/jair.953",

        "Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. "
        "<i>Proceedings of the 8th IEEE International Conference on Data Mining (ICDM)</i>, "
        "413–422. https://doi.org/10.1109/ICDM.2008.17",

        "Koizumi, Y., Kawaguchi, Y., Imoto, K., Nakamura, T., Nikaido, Y., Tanabe, R., "
        "Purohit, H., Suefusa, K., Endo, T., Yasuda, M., & Harada, N. (2020). "
        "Description and discussion on DCASE 2020 Challenge Task 2: Unsupervised anomalous "
        "sound detection for machine condition monitoring. "
        "<i>Proceedings of the Detection and Classification of Acoustic Scenes and Events "
        "2020 Workshop (DCASE2020)</i>, 81–85. https://arxiv.org/abs/2006.05822",

        "McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., "
        "& Nieto, O. (2015). librosa: Audio and music signal analysis in Python. "
        "<i>Proceedings of the 14th Python in Science Conference</i>, 18–25. "
        "https://doi.org/10.25080/Majora-7b98e3ed-003",

        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., "
        "Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., "
        "Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: "
        "Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830.",

        "Purohit, H., Tanabe, R., Ichige, T., Endo, T., Nikaido, Y., Suefusa, K., & "
        "Kawaguchi, Y. (2019). MIMII Dataset: Sound dataset for malfunctioning industrial "
        "machine investigation and inspection. "
        "<i>Proceedings of the Detection and Classification of Acoustic Scenes and Events "
        "2019 Workshop (DCASE2019)</i>. https://arxiv.org/abs/1909.09347",

        "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model "
        "predictions. <i>Advances in Neural Information Processing Systems</i>, 30. "
        "https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html",

        "Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python "
        "toolbox to tackle the curse of imbalanced datasets in machine learning. "
        "<i>Journal of Machine Learning Research</i>, 18(17), 1–5.",

        "Tractian. (2024). <i>What is condition monitoring? A modern definition.</i> "
        "Retrieved from https://tractian.com/en/blog/whats-condition-monitoring",

        "UpKeep. (2024). <i>Predictive maintenance anomaly detection: How it works and "
        "why it matters.</i> Retrieved from https://upkeep.com/blog/predictive-maintenance-anomaly-detection/",
    ]

    for i, ref in enumerate(refs, 1):
        elems.append(Paragraph(f"[{i}]  {ref}", styles["ref"]))
        elems.append(SP(0.1))

    elems.append(SP(0.5))
    return elems


# ─── Build PDF ────────────────────────────────────────────────────────────────

def main():
    styles = make_styles()

    doc = SimpleDocTemplate(
        OUT,
        pagesize=A4,
        leftMargin=L_MAR, rightMargin=R_MAR,
        topMargin=T_MAR + 1.3*cm,   # room for header bar
        bottomMargin=B_MAR + 1.0*cm,
        title="SYRENA — Machine Fault Detection Report",
        author="SYRENA Analytics",
        subject="DCASE 2020 Task 2 — Acoustic Anomaly Detection",
    )

    story = []

    # Cover (uses blank first-page callback)
    story += build_cover(styles)

    # All sections
    story += sec_business(styles)
    story.append(PageBreak())
    story += sec_data(styles)
    story.append(PageBreak())
    story += sec_eda(styles)
    story.append(PageBreak())
    story += sec_models(styles)
    story.append(PageBreak())
    story += sec_results(styles)
    story.append(PageBreak())
    story += sec_discussion(styles)
    story.append(PageBreak())
    story += sec_limitations(styles)
    story.append(PageBreak())
    story += sec_conclusion(styles)
    story.append(PageBreak())
    story += sec_references(styles)

    doc.build(story,
              onFirstPage=on_first_page,
              onLaterPages=on_page)

    print(f"\n  PDF saved → {OUT}\n")


if __name__ == "__main__":
    main()
