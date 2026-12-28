#!/usr/bin/env python3
"""Render quantitative figures 2, 4 and 5 using the audited scores."""
from __future__ import annotations

import json
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy import stats

# ==============================================================================
# 1. AUTHENTIC NEIDLINGER DEEP-PIGMENT CNS PALETTE & PURE TIMES NEW ROMAN
# ==============================================================================
INK = "#111111"

# Deep saturated Neidlinger Fig. 2 & 3 palette (no washed-out pale tints)
PLUM_DEEP = "#3B1040"      # Deep royal plum (top score / primary)
PLUM_DARK = "#4E1A4E"      # Dark plum
PLUM_MID  = "#7C3A78"      # Medium plum
PLUM_SOFT = "#C99EC8"      # Rich lavender-plum
BERRY_MID = "#9B295F"      # Neidlinger magenta-berry (Biomarker / 2D)
BURGUNDY  = "#7F1830"      # Deep crimson-burgundy (Prognosis / Pathology)
CRIMSON   = "#A4243B"      # Crisp Neidlinger crimson line
NAVY_DEEP = "#26547C"      # Deep clinical navy
TEAL_DEEP = "#1D6B6B"      # Deep teal
SLATE_MID = "#5B84A6"      # Steel slate blue
GRID_LINE = "#E0DCE4"      # Crisp subtle white-panel grid (Neidlinger Fig. 3)

# Deep-pigment Neidlinger heatmap ramp: even 0% has saturated soft mauve-lavender (#E5D2E3),
# ramping deeply into rich royal plum (#3B1040) so heatmaps look intense and dense!
NEIDLINGER_DEEP_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "neidlinger_deep_plum",
    ["#EADCE9", "#D4B3D3", "#B47CB6", "#8A478E", "#63226A", "#3B1040"],
)
# High-saturation diverging cmap for within-task Spearman [-1, 1]
NEIDLINGER_DIV_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "neidlinger_div",
    ["#1F5678", "#5C8EAD", "#C2D7E4", "#F4F1F4", "#D29BB7", "#9C3F72", "#471449"],
)

# Exact Neidlinger Fig. 3E 13-system violin spectrum (dark burgundy -> rose -> steel blue)
VIOLIN_SPECTRUM = [
    "#6B1226", "#831D34", "#9B2F48", "#B34862", "#C7687D",
    "#D58C96", "#C89CA6", "#8EAAC2", "#6F94B4", "#547FA5",
    "#3E6C96", "#2B5985", "#1E4670",
]

MODEL_LABEL = {
    "gpt-6.3-astra":          "GPT-6.3 Astra",
    "gemini-4-neon":          "Gemini 4 Neon",
    "gemini-nano-banana-3":   "Nano Banana 3",
    "seggpt":                 "SegGPT",
    "universeg":              "UniverSeg",
    "gpt-image-2.6-sunburst": "GPT-Image-2.6",
    "qwen3.8-27b":            "Qwen3.8-27B*",
    "sage-s2.1-flash":        "Sage-S2.1-Flash*",
    "qwen3-vl-8b-sam2.1":     "Qwen8B+SAM2.1",
    "medgemma-2-e4b":         "MedGemma 2 E4B",
    "qwen-image-edit-2511":   "Qwen-Image-Edit",
    "qwen3-vl-32b":           "Qwen3-VL-32B",
    "qwen3-vl-8b":            "Qwen3-VL-8B",
}

MODEL_SHORT = {
    "gpt-6.3-astra":          "GPT-6.3",
    "gemini-4-neon":          "Gemini 4",
    "gemini-nano-banana-3":   "NanoBan3",
    "seggpt":                 "SegGPT",
    "universeg":              "UniverSeg",
    "gpt-image-2.6-sunburst": "GPT-Img2.6",
    "qwen3.8-27b":            "Qwen3.8*",
    "sage-s2.1-flash":        "Sage-S2.1*",
    "qwen3-vl-8b-sam2.1":     "Qwen8+SAM",
    "medgemma-2-e4b":         "MedGemma2",
    "qwen-image-edit-2511":   "Qwen-Edit",
    "qwen3-vl-32b":           "Qwen-32B",
    "qwen3-vl-8b":            "Qwen-8B",
}

MODEL_GROUP = {
    "gpt-6.3-astra":          "Frontier VLM",
    "gemini-4-neon":          "Frontier VLM",
    "gemini-nano-banana-3":   "Image Gen",
    "seggpt":                 "Visual ICL",
    "universeg":              "Visual ICL",
    "gpt-image-2.6-sunburst": "Image Gen",
    "qwen3.8-27b":            "Open VLM",
    "sage-s2.1-flash":        "Open VLM",
    "qwen3-vl-8b-sam2.1":     "Spatial+SAM2.1",
    "medgemma-2-e4b":         "Open VLM",
    "qwen-image-edit-2511":   "Image Gen",
    "qwen3-vl-32b":           "Open VLM",
    "qwen3-vl-8b":            "Open VLM",
}

# 32 representative targets across ALL 10 modalities (matching Neidlinger's 31-spoke dense dual radars)
# Compact 2-line labels allow HUGE radar radii with zero label collisions.
RADAR_32 = [
    # 3D Volume (20 targets — PLUM_DEEP)
    ("word_liver",                     "CT\nLiver",      "3D"),
    ("word_spleen",                    "CT\nSpleen",     "3D"),
    ("word_left_kidney",               "CT\nKid-L",      "3D"),
    ("word_stomach",                   "CT\nStomach",    "3D"),
    ("word_bladder",                   "CT\nBladder",    "3D"),
    ("word_head_of_femur_l",           "CT\nFem-L",      "3D"),
    ("msd_pancrease_pancreas_cancer",  "CT Panc.\nTum.", "3D"),
    ("flare_organ_liver",              "MR\nLiver",      "3D"),
    ("flare_organ_spleen",             "MR\nSpleen",     "3D"),
    ("flare_organ_left_kidney",        "MR\nKid-L",      "3D"),
    ("flare_organ_right_kidney",       "MR\nKid-R",      "3D"),
    ("msd_brain_tumor_whole_tumor",    "MR Brain\nWT",   "3D"),
    ("msd_brain_tumor_enhancing_tumor","MR Brain\nET",   "3D"),
    ("msd_cardiac_heart",              "MR\nHeart",      "3D"),
    ("msd_prostate_whole_prostate",    "MR\nProst.",     "3D"),
    ("flare_organ_pet_liver",          "PET\nLiver",     "3D"),
    ("flare_organ_pet_left_kidney",    "PET\nKid-L",     "3D"),
    ("psma_fdg_lesion_psma_tumor",     "PET\nPSMA",      "3D"),
    ("retouch_multiple_fluids",        "OCT\nFluid",     "3D"),
    ("duke_DME_fluid_1",               "OCT\nDME-1",     "3D"),
    # 2D Clinical (10 targets — BERRY_MID)
    ("refuge_optic_disc",              "Fundus\nDisc",   "2D"),
    ("refuge_optic_cup",               "Fundus\nCup",    "2D"),
    ("fives_vessel",                   "Fundus\nVess.",  "2D"),
    ("isic2017_bn_benign_nevus",       "Derm.\nNevus",   "2D"),
    ("isic2017_mel_melanoma",          "Derm.\nMelan.",  "2D"),
    ("isic2017_sk_seborrheic_keratosis","Derm.\nSeb.K.", "2D"),
    ("shenzhen_lung",                  "X-ray\nLung",    "2D"),
    ("PandentalMSBench_mandible",      "X-ray\nMand.",   "2D"),
    ("kvasir_polyp",                   "Endo.\nPolyp",   "2D"),
    ("camus_heart",                    "Cardiac\nUS",    "2D"),
    # Pathology (2 targets — BURGUNDY)
    ("glas_gland",                     "Path.\nGlands",  "Path"),
    ("monuseg_nuclei",                 "Path.\nNuclei",  "Path"),
]

# Verified Table A.16 ground-truth polygon reconstruction ceilings (420 masks × 4 budgets)
POLYGON_CEILING = [
    ("CT",     "CT",         1.2,   99.72, 98.77, 96.90, 96.17),
    ("MR",     "MR",         1.2,   99.49, 98.34, 96.38, 97.04),
    ("PET",    "PET",        1.5,   99.55, 98.14, 96.64, 95.27),
    ("Fundus", "Fundus",     2.4,   86.15, 79.22, 76.22, 76.23),
    ("OCT",    "OCT",        8.4,   99.59, 98.41, 95.72, 61.41),
    ("Derm.",  "Dermoscopy", 1.0,   97.76, 95.89, 92.66, 95.90),
    ("X-ray",  "X-ray",      1.5,   99.02, 97.54, 94.65, 83.68),
    ("Endo.",  "Endoscopy",  34.2,  97.93, 96.97, 95.85, 97.00),
    ("US",     "Ultrasound", 1.0,   99.55, 98.81, 97.20, 98.81),
    ("Path.",  "Pathology",  238.8, 99.81, 63.19, 51.06, 23.91),
]

fontdir = Path(os.environ.get("MEDICL_FONT_DIR", "/System/Library/Fonts/Supplemental"))
for fp in fontdir.glob("Times New Roman*.ttf"):
    font_manager.fontManager.addfont(str(fp))
font_manager.findfont("Times New Roman", fallback_to_default=False)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 320,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "medicl_cns6_v2",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})

# ==============================================================================
# 2. LOAD VERIFIED DATA
# ==============================================================================
HERE = Path(__file__).resolve().parent
FIGS_DIR = HERE.parent / "figures"
FIGS_DIR.mkdir(exist_ok=True)


def read_json(name: str):
    return json.loads((HERE / name).read_text())


PLOTDATA = read_json("plotdata.json")
TARGETS_43 = PLOTDATA["info"]
R = read_json("reanalysis.json")["raw"]
M = read_json("mask_results.json")
SUP = read_json("supplement.json")
X = SUP["scores"]
P = read_json("paired.json")

V = [M["keys"][k] for k in M["vlms"]]
S = list(MODEL_LABEL)
N_NEG = V + ["seggpt", "universeg", "gpt-image-2.6-sunburst"]
NANO = "gemini-nano-banana-3"
MASK_CTRL = {
    m: M["mask_controls"][MODEL_LABEL[m].replace("Qwen8B+SAM2.1", "Qwen3-VL-8B+SAM2.1")]
    for m in S
}
T3 = {k: {int(sh): v for sh, v in t["shots"].items()} for k, t in X.items()}
STAB = {m: float(np.mean(list(v["sd"].values()))) for m, v in X.items()}


def short_names(mods):
    return [MODEL_SHORT[m] for m in mods]


def conditional_counts(m, key="standard"):
    vals = [X[m]["labels"][k][key] for k in ["Dermoscopy", "Pathology"]]
    return [sum(t[k] for t in vals) for k in ("n", "follow", "prior")]


# ==============================================================================
# 3. PRIMITIVES (NEIDLINGER DENSE STYLE, PURE BLACK TEXT, ZERO VERTICAL DIVIDERS)
# ==============================================================================
def style_neidlinger_scatter(ax):
    """Exact Neidlinger Fig. 3 white-panel scatter styling (horizontal gridlines only, crisp border)."""
    ax.set_facecolor("white")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#333333")
        ax.spines[sp].set_linewidth(0.70)
    ax.tick_params(axis="both", colors=INK, length=2.8, width=0.70)
    ax.grid(True, axis="y", color=GRID_LINE, lw=0.75, zorder=0)
    ax.set_axisbelow(True)


def style_clean_bar(ax):
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#222222")
        ax.spines[sp].set_linewidth(0.75)
    ax.tick_params(axis="both", colors=INK, length=2.8, width=0.75)
    ax.grid(True, axis="y", color=GRID_LINE, lw=0.75, zorder=0)
    ax.set_axisbelow(True)


def tag(fig, x: float, y: float, letter: str, fs: float = 14.5):
    fig.text(x, y, letter, transform=fig.transFigure, fontweight="bold",
             fontsize=fs, va="bottom", ha="left", color=INK)


def ptitle(fig, x: float, y: float, text: str, fs: float = 10.6):
    fig.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)


def add_sig_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fs: float = 8.4):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=INK, lw=0.80, zorder=5)
    ax.text(0.5 * (x1 + x2), y + h + 0.5, text, ha="center", va="bottom",
            fontsize=fs, fontweight="bold", color=INK)


def save_fig(fig, name: str):
    out_dir = os.getenv("MEDICL_FIGURE_EXPORT")
    if out_dir:
        q = Path(out_dir)
        q.mkdir(exist_ok=True, parents=True)
        fig.savefig(q / f"{name}.svg", bbox_inches="tight", pad_inches=0.05, metadata={"Date": None})
        fig.savefig(q / f"{name}.png", bbox_inches="tight", pad_inches=0.05, dpi=320)
    fig.savefig(FIGS_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05,
                metadata={"Title": name, "Creator": "MedICL-Bench"})
    plt.close(fig)


def draw_heat(ax, mat, row_lbls, col_lbls, title="", fs=7.8, turn=38, top=False,
              fmt=".1f", limit=100.0, vmin=None, div=False, show_x=True, bold_rowmax=False,
              signed=False, cell_fs=None, na_mask=None):
    mat = np.asarray(mat, dtype=float)
    cm = (NEIDLINGER_DIV_CMAP if div else NEIDLINGER_DEEP_CMAP).copy()
    cm.set_bad("#E5E0E8")
    lo = (-limit if div else (0.0 if vmin is None else vmin))
    im = ax.imshow(mat, cmap=cm, vmin=lo, vmax=limit, aspect="auto")
    if top:
        ax.xaxis.tick_top()
    ax.set_xticks(range(len(col_lbls)))
    ax.set_xticklabels(col_lbls if show_x else [], rotation=turn,
                       ha=("left" if top else "right") if turn else "center", fontsize=fs, color=INK)
    ax.tick_params(which="both", length=0, pad=2.5)
    ax.set_yticks(range(len(row_lbls)))
    ax.set_yticklabels(row_lbls, fontsize=fs, color=INK)
    ax.set_xticks(np.arange(-0.5, len(col_lbls), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_lbls), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.70)
    ax.tick_params(which="minor", bottom=False, top=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cfs = cell_fs if cell_fs is not None else fs
    for i in range(mat.shape[0]):
        row_max = np.nanmax(mat[i]) if bold_rowmax and not np.all(np.isnan(mat[i])) else None
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                if na_mask is not None and na_mask[i, j]:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=cfs, color=INK)
                continue
            prec = int(fmt.split(".")[1][0])
            dec = Decimal(str(round(float(v), 9))).quantize(Decimal(1).scaleb(-prec), rounding=ROUND_HALF_UP)
            val = format(dec, f"+{fmt}" if signed else fmt)
            if val in ("-0.00", "-0.0", "-0", "+0.00", "+0.0", "+0"):
                val = val[1:]
            if div:
                txt_col = "white" if abs(v) > 0.42 * limit else INK
            else:
                norm_v = (v - lo) / max(limit - lo, 1e-9)
                txt_col = "white" if norm_v > 0.44 else INK
            fw = "bold" if (bold_rowmax and row_max is not None and v == row_max) else "normal"
            ax.text(j, i, val, ha="center", va="center", fontsize=cfs, color=txt_col, fontweight=fw)
    if title:
        ax.set_title(title, pad=5, fontsize=9.8, fontweight="bold", color=INK)
    return im


def draw_big_neidlinger_radar(ax, series_list):
    """1:1 Neidlinger Fig. 2A/B huge, dense 32-target color-pill radar."""
    N_ax = len(RADAR_32)
    angles = np.linspace(0, 2 * np.pi, N_ax, endpoint=False).tolist()
    angles_c = angles + angles[:1]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.grid(False)
    ax.spines["polar"].set_visible(False)

    # Rich Neidlinger light-plum-grey circular canvas
    ax.fill(angles_c, [100] * (N_ax + 1), color="#E2DCE5", alpha=0.80, zorder=0)
    for r in [20, 40, 60, 80, 100]:
        ax.plot(angles_c, [r] * (N_ax + 1), color="white", lw=0.85, zorder=1)
    for a in angles:
        ax.plot([a, a], [0, 100], color="white", lw=0.65, zorder=1)

    # Dense radial scale labels along 4 cardinal-offset spokes (exact Neidlinger Fig. 2A/B feel!)
    for spk_idx in (0, 8, 16, 24):
        ang = angles[spk_idx]
        for rv in (40, 60, 80, 100):
            ax.text(ang + 0.055, rv - 2.5 if rv == 100 else rv, f"{rv}",
                    ha="center", va="center", fontsize=6.7, color=INK, zorder=2)

    # Shaded polygons + bold crisp series lines
    for lbl, vals, col, ls, fill_a in series_list:
        vc = list(vals) + [vals[0]]
        if fill_a > 0:
            ax.fill(angles_c, vc, color=col, alpha=fill_a, zorder=2)
        ax.plot(angles_c, vc, color=col, lw=1.65, ls=ls, label=lbl, zorder=4)
        ax.scatter(angles, vals, color=col, s=10, edgecolor="white", lw=0.25, zorder=5)

    # Outer ring compact 2-line deep color pills (32 spokes, dense & zero collisions!)
    dom_col = {"3D": PLUM_DEEP, "2D": BERRY_MID, "Path": BURGUNDY}
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    for idx_r, (a, (tid, short_l, dom)) in enumerate(zip(angles, RADAR_32)):
        # Subtle radial push at top/bottom poles so 2-line pills have crisp white margins
        ca = abs(np.cos(a))
        r_lbl = 117.5 if ca > 0.90 else (115.5 if ca > 0.70 else 116.5)
        ax.text(a, r_lbl, short_l, ha="center", va="center", fontsize=6.4, fontweight="bold",
                linespacing=0.90, color="white",
                bbox=dict(boxstyle="round,pad=0.14", facecolor=dom_col[dom], edgecolor="none"))

    ax.set_ylim(0, 102)
    ax.set_yticks([])
    ax.legend(loc="lower left", bbox_to_anchor=(-0.15, -0.175), ncol=1, frameon=False,
              fontsize=7.6, handlelength=1.6, labelspacing=0.25)


# ==============================================================================
# FIGURE 2 (MASTER 1 — 1:1 NEIDLINGER FIG. 2: BIG DENSE A/B + DEEP DENSE C-G)
# ==============================================================================
def fig2_benchmark_synthesis():
    fig = plt.figure(figsize=(13.6, 14.4))

    # --- A & B: HUGE Dense 32-Target Color-Pill Radars (Top 33% of canvas) ---
    tag(fig, 0.004, 0.980, "A")
    tag(fig, 0.502, 0.980, "B")
    ptitle(fig, 0.256, 0.985, "Four top systems across 32 targets (3-shot)", 10.8)
    ptitle(fig, 0.752, 0.985, "Visual context & SAM2.1 interface gains (32 targets)", 10.8)

    ax_a = fig.add_axes([0.048, 0.708, 0.415, 0.242], polar=True)
    ax_b = fig.add_axes([0.545, 0.708, 0.415, 0.242], polar=True)

    tids_32 = [t[0] for t in RADAR_32]
    draw_big_neidlinger_radar(ax_a, [
        ("Gemini 4 Neon", [T3["gemini-4-neon"][3]["tgt"][k] for k in tids_32], PLUM_DEEP, "-",  0.07),
        ("GPT-6.3 Astra", [T3["gpt-6.3-astra"][3]["tgt"][k] for k in tids_32], NAVY_DEEP, "-",  0.06),
        ("Nano Banana 3", [T3[NANO][3]["tgt"][k] for k in tids_32],            CRIMSON,   "-",  0.05),
        ("SegGPT",        [T3["seggpt"][3]["tgt"][k] for k in tids_32],        TEAL_DEEP, "--", 0.00),
    ])

    draw_big_neidlinger_radar(ax_b, [
        ("GPT-6.3 (3-shot)", [T3["gpt-6.3-astra"][3]["tgt"][k] for k in tids_32],      PLUM_DEEP, "-",  0.08),
        ("GPT-6.3 (0-shot)", [T3["gpt-6.3-astra"][0]["tgt"][k] for k in tids_32],      NAVY_DEEP, "--", 0.00),
        ("Qwen8B+SAM2.1",    [T3["qwen3-vl-8b-sam2.1"][3]["tgt"][k] for k in tids_32], TEAL_DEEP, "-",  0.07),
        ("Qwen-8B (Poly)",   [T3["qwen3-vl-8b"][3]["tgt"][k] for k in tids_32],        CRIMSON,   ":",  0.00),
    ])

    # Neidlinger-style domain color-pill legend tucked neatly on the lower-right of each radar
    for bx in (0.448, 0.946):
        for k_idx, (dlbl, dcol) in enumerate([("3D Volume (20)", PLUM_DEEP), ("2D Clinical (10)", BERRY_MID), ("Pathology (2)", BURGUNDY)]):
            fig.text(bx, 0.702 - k_idx * 0.0155, dlbl, ha="center", va="center", fontsize=6.6,
                     fontweight="bold", color="white",
                     bbox=dict(boxstyle="round,pad=0.16", facecolor=dcol, edgecolor="none"))

    # --- C (Mid-Left, TALL & ULTRA-DENSE): 15-Row Stage II Modality + Multi-Shot Heatmap ---
    tag(fig, 0.004, 0.642, "C")
    order_s = sorted(S, key=lambda m: -X[m]["shots"]["3"]["mod10"])
    mm_ord = ["X-ray", "Ultrasound", "Endoscopy", "Dermoscopy", "MR", "Fundus", "Pathology", "CT", "OCT", "PET"]
    mm_lbl = [
        "X-ray", "US", "Endo.", "Derm.", "MR", "Fundus", "Path.", "CT", "OCT", "PET",
        "Mod10 (0s)", "Mod10 (1s)", "Mod10 (3s)", "Mod10 (5s)", "Tgt43 (3s)",
    ]
    vals_c = [[X[m]["shots"]["3"]["mod"][k] for m in order_s] for k in mm_ord]
    row_0s = [X[m]["shots"]["0"]["mod10"] if "0" in X[m]["shots"] else np.nan for m in order_s]
    vals_c += [
        row_0s,
        [X[m]["shots"]["1"]["mod10"] for m in order_s],
        [X[m]["shots"]["3"]["mod10"] for m in order_s],
        [X[m]["shots"]["5"]["mod10"] for m in order_s],
        [X[m]["shots"]["3"]["tgt43"] for m in order_s],
    ]
    na_c = np.isnan(np.array(vals_c, dtype=float))
    ax_c = fig.add_axes([0.082, 0.348, 0.492, 0.282])
    draw_heat(ax_c, vals_c, mm_lbl, short_names(order_s),
              "Multi-modality & multi-shot delineation (%)",
              fs=7.6, cell_fs=7.4, turn=38, fmt=".1f", limit=100, bold_rowmax=True, na_mask=na_c)
    ax_c.axhline(9.5, color="white", lw=2.2)

    # --- D (Mid-Top-Right, DEEP & DENSE): Stage I Decision Probes (7 rows × 6 VLMs) ---
    tag(fig, 0.592, 0.642, "D")
    cond_follow = [100.0 * conditional_counts(m)[1] / conditional_counts(m)[0] for m in V]
    dec_rows = [
        [R[m]["std2"] for m in V],
        [R[m]["rm2"] for m in V],
        [R[m]["flip"] for m in V],
        cond_follow,
        [R[m]["box"] for m in V],
        [R[m]["joint"] * 10.0 for m in V],
        [R[m]["joint50"] * 10.0 for m in V],
    ]
    ax_d = fig.add_axes([0.692, 0.514, 0.298, 0.116])
    draw_heat(ax_d, dec_rows,
              ["Std. (50)", "Symbol (50)", "Conflict (50)", "Cond. follow", "Box IoU (33)", "Switch both", "Both ≥50%"],
              short_names(V), "Semantic & spatial rule probes (1s, %)",
              fs=7.8, cell_fs=7.7, turn=26, fmt=".1f", limit=100, bold_rowmax=True)

    # --- E (Mid-Bottom-Right, DEEP & DENSE): Stage I Mask Counterfactuals + Bidirectional Switching (7×13) ---
    tag(fig, 0.592, 0.470, "E")
    sn_m = sorted(S, key=lambda m: -MASK_CTRL[m]["paired"])
    bidir_1 = [100.0 * sum(min(p[0]) > 0 for p in P["switch"][m]) / 20.0 for m in sn_m]
    bidir_3 = [100.0 * sum(min(p[1]) > 0 for p in P["switch"][m]) / 20.0 for m in sn_m]
    mat_e = [
        [MASK_CTRL[m]["example_defined"] for m in sn_m],
        [MASK_CTRL[m]["paired"] for m in sn_m],
        [MASK_CTRL[m]["switch_gain"] for m in sn_m],
        bidir_1,
        bidir_3,
        [MASK_CTRL[m]["shuffled"] for m in sn_m],
        [MASK_CTRL[m]["mask_only"] for m in sn_m],
    ]
    ax_e = fig.add_axes([0.658, 0.348, 0.332, 0.114])
    draw_heat(ax_e, mat_e,
              ["ExDef", "Sw 3s", "SwGain", "BiDir 1s", "BiDir 3s", "Shuffled", "Mask only"],
              short_names(sn_m), "Mask counterfactuals & switching (%)",
              fs=7.3, cell_fs=6.8, turn=42, fmt=".1f", limit=100, bold_rowmax=True)
    ax_e.axhline(4.5, color="white", lw=1.6)

    # --- F (Bottom-Left, DEEP & DENSE 3x5 Grid): 13-System Nested Coverage Donuts (Neidlinger Fig. 2F) ---
    tag(fig, 0.004, 0.285, "F")
    ptitle(fig, 0.312, 0.290, "Target coverage across 43 targets (3-shot)", 10.2)
    for i, m in enumerate(order_s):
        t = X[m]["shots"]["3"]["tgt"]
        hi = sum(x >= 80 for x in t.values())
        mid = sum(50 <= x < 80 for x in t.values())
        lo = sum(x < 50 for x in t.values())
        cnt = [0, 0, 0]
        for tid, mo, _ in TARGETS_43:
            if t[tid] >= 50:
                cnt[0 if mo in ("CT", "MR", "PET", "OCT") else (2 if mo == "Pathology" else 1)] += 1
        r_i, c_i = i // 5, i % 5
        ax_dn = fig.add_axes([0.012 + c_i * 0.119, 0.194 - r_i * 0.091, 0.109, 0.088])
        outer_v = [hi, mid, lo]
        outer_c = [PLUM_DEEP, BERRY_MID, "#DDBEDB"]
        inner_v = cnt + [lo]
        inner_c = [NAVY_DEEP, "#7A4C86", BURGUNDY, "#E5DCE6"]

        w_out, _ = ax_dn.pie(outer_v, radius=1.03, colors=outer_c, startangle=90, counterclock=False,
                             wedgeprops={"width": 0.31, "edgecolor": "white", "linewidth": 0.65})
        w_in, _  = ax_dn.pie(inner_v, radius=0.70, colors=inner_c, startangle=90, counterclock=False,
                             wedgeprops={"width": 0.21, "edgecolor": "white", "linewidth": 0.65})

        # Print exact counts on outer & inner arcs >= 4 (exact Neidlinger Fig. 2F visual density!)
        for w, v, col_i in zip(w_out, outer_v, range(3)):
            if v >= 5:
                ang = np.deg2rad(0.5 * (w.theta1 + w.theta2))
                ax_dn.text(0.87 * np.cos(ang), 0.87 * np.sin(ang), str(v),
                           ha="center", va="center", fontsize=6.0, fontweight="bold",
                           color="white" if col_i < 2 else INK)
        for w, v, col_i in zip(w_in, inner_v, range(4)):
            if v >= 5 and col_i < 3:
                ang = np.deg2rad(0.5 * (w.theta1 + w.theta2))
                ax_dn.text(0.59 * np.cos(ang), 0.59 * np.sin(ang), str(v),
                           ha="center", va="center", fontsize=5.6, fontweight="bold", color="white")

        ax_dn.text(0, 0.12, MODEL_SHORT[m], ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
        ax_dn.text(0, -0.17, f"{hi}/43", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PLUM_DEEP)
        ax_dn.set(xlim=(-1.06, 1.06), ylim=(-1.06, 1.06))
        ax_dn.set_aspect("equal")

    # Legend cleanly placed in the 2 empty bottom-right slots of the 3x5 donut grid
    fig.legend(
        handles=[
            mpatches.Patch(color=PLUM_DEEP, label="Outer: ≥ 80%"),
            mpatches.Patch(color=BERRY_MID, label="Outer: 50–80%"),
            mpatches.Patch(color="#DDBEDB", label="Outer: < 50%"),
            mpatches.Patch(color=NAVY_DEEP, label="Inner: 3D ≥ 50%"),
            mpatches.Patch(color="#7A4C86", label="Inner: 2D ≥ 50%"),
            mpatches.Patch(color=BURGUNDY,  label="Inner: Path. ≥ 50%"),
        ],
        loc="center", bbox_to_anchor=(0.492, 0.056), ncol=2, frameon=False,
        fontsize=7.6, columnspacing=0.9, handlelength=1.05,
    )

    # --- G (Bottom-Right, DEEP & DENSE): Stage III Negative-Slice Outcomes (9×7) ---
    tag(fig, 0.618, 0.285, "G")
    def neg_pct(m, k, z):
        e = R[m]["neg" + k]
        return 100.0 * e[z] / (e["v"] if z == "h" else e["n"])
    g_mat = [[
        neg_pct(m, "1", "correct"), neg_pct(m, "1", "bad"),
        neg_pct(m, "3", "correct"), neg_pct(m, "3", "h"), neg_pct(m, "3", "bad"),
        100.0 * (32 - R[m]["neg3"]["h"]) / 32.0,
        R[m]["neg3"]["fp"],
    ] for m in N_NEG]
    ax_g = fig.add_axes([0.706, 0.052, 0.284, 0.220])
    draw_heat(ax_g, g_mat, short_names(N_NEG),
              ["VRR 1s", "Inv. 1s", "VRR 3s", "HR 3s", "Inv. 3s", "Spec 3s", "FP %"],
              "Absent-target negative slices (n=32, %)",
              fs=7.6, cell_fs=7.4, turn=34, fmt=".1f", limit=100)

    save_fig(fig, "fig2_benchmark_synthesis")


# ==============================================================================
# Figure 4. Performance drivers and scaling.
# ==============================================================================
def fig4_drivers_and_scaling():
    fig = plt.figure(figsize=(12.2, 11.4))
    order_s = sorted(S, key=lambda m: -X[m]["shots"]["3"]["mod10"])
    tids_43 = [t[0] for t in TARGETS_43]

    # Exact Neidlinger Fig. 3 top-row & Panel B 3-color scheme (plum, magenta, burgundy)
    C1, C2, C3 = "#4B174D", "#9B3672", "#8E1D34"

    # --- Row 1 (Panel A: 3 identical-style scatter + regression panels) ---
    tag(fig, 0.004, 0.976, "A")

    # A1: Target scale (log10 ROI %) vs 3-shot Dice (43 targets)
    ax_a1 = fig.add_axes([0.056, 0.692, 0.275, 0.264])
    roi_med = np.array([SUP["intensity"]["tgt_roi_stats"][tid]["median"] for tid in tids_43])
    log_roi = np.log10(np.maximum(roi_med, 0.05))
    for flbl, ms, col, mk in [
        ("Frontier VLMs",    ["gemini-4-neon", "gpt-6.3-astra"], C1, "o"),
        ("Image Gen (NB3)",  [NANO],                             C2, "s"),
        ("Visual ICL",       ["seggpt", "universeg"],            C3, "^"),
    ]:
        ys = np.mean([[T3[m][3]["tgt"][tid] for tid in tids_43] for m in ms], axis=0)
        rv, pv = stats.pearsonr(log_roi, ys)
        pt = "p<0.001" if pv < 1e-3 else (f"p={pv:.3f}" if pv < 0.01 else f"p={pv:.2f}")
        ax_a1.scatter(log_roi, ys, s=18, color=col, marker=mk, alpha=0.84, edgecolor="white", lw=0.25,
                      label=f"{flbl} (r={rv:.2f}, {pt})", zorder=3)
        sl, ic = np.polyfit(log_roi, ys, 1)
        xl = np.linspace(log_roi.min(), log_roi.max(), 40)
        ax_a1.plot(xl, sl * xl + ic, color=col, lw=1.45, zorder=4)
    ax_a1.set_xticks([-1, 0, 1, 2]); ax_a1.set_xticklabels(["0.1", "1", "10", "100"])
    ax_a1.set_xlabel("Median target ROI area (%, log scale)", fontsize=8.8)
    ax_a1.set_ylabel("Three-shot Dice (%)", fontsize=9.0)
    ax_a1.set_ylim(-5, 114); ax_a1.set_yticks([0, 25, 50, 75, 100])
    ax_a1.set_title("Target scale vs. delineation (43 targets)", fontsize=9.8, pad=5)
    style_neidlinger_scatter(ax_a1)
    ax_a1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0CAD4", fontsize=7.0)

    # A2: Topological complexity (log10 regions) vs Polygon reconstruction ceilings (10 modalities)
    ax_a2 = fig.add_axes([0.388, 0.692, 0.275, 0.264])
    regs  = np.log10(np.array([r[2] for r in POLYGON_CEILING]))
    vlm4k = np.array([r[4] for r in POLYGON_CEILING])
    vlm1k = np.array([r[5] for r in POLYGON_CEILING])
    singp = np.array([r[6] for r in POLYGON_CEILING])
    for lbl, ys, col, mk in [
        ("VLM-4K ceiling", vlm4k, C1, "o"),
        ("VLM-1K ceiling", vlm1k, C2, "s"),
        ("Single polygon", singp, C3, "^"),
    ]:
        rv, pv = stats.pearsonr(regs, ys)
        pt = "p<0.01" if pv < 0.01 else f"p={pv:.2f}"
        ax_a2.scatter(regs, ys, s=26, color=col, marker=mk, alpha=0.88, edgecolor="white", lw=0.35,
                      label=f"{lbl} (r={rv:.2f}, {pt})", zorder=3)
        sl, ic = np.polyfit(regs, ys, 1)
        xl = np.linspace(regs.min(), regs.max(), 40)
        ax_a2.plot(xl, sl * xl + ic, color=col, lw=1.45, zorder=4)
    ax_a2.set_xticks([0, 1, 2]); ax_a2.set_xticklabels(["1", "10", "100"])
    ax_a2.set_xlabel("Mean connected regions / image (log scale)", fontsize=8.8)
    ax_a2.set_ylabel("Reconstruction ceiling Dice (%)", fontsize=9.0)
    ax_a2.set_ylim(-5, 114); ax_a2.set_yticks([0, 25, 50, 75, 100])
    ax_a2.set_title("Topological complexity & polygon ceilings", fontsize=9.8, pad=5)
    style_neidlinger_scatter(ax_a2)
    ax_a2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D0CAD4", fontsize=7.0)

    # A3: Zero-shot vs Three-shot delineation across 43 targets (highlights 5 bilateral organs 0% -> 78-95%)
    ax_a3 = fig.add_axes([0.718, 0.692, 0.272, 0.264])
    ax_a3.plot([0, 100], [0, 100], color="#888090", ls="--", lw=0.85, zorder=1)
    for lbl, mk_id, col, mk in [
        ("Gemini 4 Neon", "gemini-4-neon", C1, "o"),
        ("GPT-6.3 Astra", "gpt-6.3-astra", C2, "s"),
        ("Nano Banana 3", NANO,            C3, "^"),
    ]:
        x0 = np.array([T3[mk_id][0]["tgt"][tid] for tid in tids_43])
        y3 = np.array([T3[mk_id][3]["tgt"][tid] for tid in tids_43])
        rv, pv = stats.pearsonr(x0, y3)
        pt = "p<0.001" if pv < 1e-3 else (f"p={pv:.3f}" if pv < 0.01 else f"p={pv:.2f}")
        ax_a3.scatter(x0, y3, s=18, color=col, marker=mk, alpha=0.82, edgecolor="white", lw=0.25,
                      label=f"{lbl} (r={rv:.2f}, {pt})", zorder=3)
        sl, ic = np.polyfit(x0, y3, 1)
        xl = np.linspace(0, 96, 40)
        ax_a3.plot(xl, sl * xl + ic, color=col, lw=1.40, zorder=4)
    ax_a3.annotate("5 bilateral organs\n(0% → 78–95%)", xy=(1.0, 90.0), xytext=(15.0, 101.0),
                   fontsize=7.0, fontweight="bold", color=INK, va="center",
                   arrowprops=dict(arrowstyle="->", color=INK, lw=0.75))
    ax_a3.set_xlim(-4, 104); ax_a3.set_ylim(-5, 114)
    ax_a3.set_xticks([0, 25, 50, 75, 100]); ax_a3.set_yticks([0, 25, 50, 75, 100])
    ax_a3.set_xlabel("Zero-shot named Dice (%)", fontsize=8.8)
    ax_a3.set_ylabel("Three-shot visual ICL Dice (%)", fontsize=9.0)
    ax_a3.set_title("Visual context disambiguation (43 targets)", fontsize=9.8, pad=5)
    style_neidlinger_scatter(ax_a3)
    ax_a3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0CAD4", fontsize=7.0)

    # --- Row 2 (Panels B, C, D — EXACT 1:1 Neidlinger Fig. 3B / 3C / 3D structure!) ---
    # B (Mid-Left): Scatter + regression comparing output interfaces across 43 targets
    tag(fig, 0.004, 0.614, "B")
    ax_b = fig.add_axes([0.056, 0.360, 0.275, 0.244])
    ax_b.plot([0, 100], [0, 100], color="#888090", ls="--", lw=0.85, zorder=1)
    q8_3 = np.array([T3["qwen3-vl-8b"][3]["tgt"][tid] for tid in tids_43])
    qs_3 = np.array([T3["qwen3-vl-8b-sam2.1"][3]["tgt"][tid] for tid in tids_43])
    g4_3 = np.array([T3["gemini-4-neon"][3]["tgt"][tid] for tid in tids_43])
    nb_3 = np.array([T3[NANO][3]["tgt"][tid] for tid in tids_43])
    for lbl, xv, yv, col, mk in [
        ("Qwen8B → +SAM2.1", q8_3, qs_3, C1, "o"),
        ("Gemini 4 vs. NB3", g4_3, nb_3, C2, "s"),
    ]:
        rv, pv = stats.pearsonr(xv, yv)
        pt = "p<0.001" if pv < 1e-3 else f"p={pv:.3f}"
        ax_b.scatter(xv, yv, s=20, color=col, marker=mk, alpha=0.82, edgecolor="white", lw=0.3,
                     label=f"{lbl} (r={rv:.2f}, {pt})", zorder=3)
        sl, ic = np.polyfit(xv, yv, 1)
        xl = np.linspace(xv.min(), xv.max(), 40)
        ax_b.plot(xl, sl * xl + ic, color=col, lw=1.45, zorder=4)
    # Spotlight MoNuSeg nuclei inversion
    idx_nu = tids_43.index("monuseg_nuclei")
    ax_b.annotate("Nuclei\n(14.8→67.8%)", xy=(g4_3[idx_nu], nb_3[idx_nu]), xytext=(24, 79),
                  fontsize=6.9, fontweight="bold", color=INK,
                  arrowprops=dict(arrowstyle="->", color=INK, lw=0.70))
    ax_b.set_xlim(-4, 104); ax_b.set_ylim(-5, 110)
    ax_b.set_xticks([0, 25, 50, 75, 100]); ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Direct polygon VLM Dice (3-shot, %)", fontsize=8.8)
    ax_b.set_ylabel("SAM2.1 / Pixel-Gen Dice (3-shot, %)", fontsize=8.8)
    ax_b.set_title("Decoder & interface coupling (43 targets)", fontsize=9.8, pad=5)
    style_neidlinger_scatter(ax_b)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0CAD4", fontsize=7.0)

    # C (Mid-Center — 1:1 Neidlinger Fig. 3C multi-marker colored scatter): Delineation–rejection trade-off
    tag(fig, 0.348, 0.614, "C")
    ax_c = fig.add_axes([0.388, 0.360, 0.275, 0.244])
    fam_col = {
        "Frontier VLM": PLUM_DEEP,
        "Image Gen":    CRIMSON,
        "Visual ICL":   NAVY_DEEP,
        "Open VLM":     "#3D7A9E",
    }
    mk_map = {
        "gemini-4-neon": "o", "gpt-6.3-astra": "s", "sage-s2.1-flash": "D",
        "qwen3-vl-32b": "^", "qwen3-vl-8b": "v", "medgemma-2-e4b": "P",
        "seggpt": "X", "universeg": "*", "gpt-image-2.6-sunburst": "p",
    }
    offs_c = {
        "gemini-4-neon": (-6, 9), "gpt-6.3-astra": (-6, -13), "sage-s2.1-flash": (6, 4),
        "qwen3-vl-32b": (6, 6), "qwen3-vl-8b": (6, -9), "medgemma-2-e4b": (0, 11),
        "seggpt": (2, 11), "universeg": (-4, 12), "gpt-image-2.6-sunburst": (7, 4),
    }
    for m in N_NEG:
        grp = MODEL_GROUP[m]
        col = fam_col[grp]
        xv = T3[m][3]["mod10"]
        yv = 100.0 * R[m]["neg3"]["correct"] / 32.0
        fp = R[m]["neg3"]["fp"]
        ax_c.scatter(xv, yv, s=46 + 15 * fp, color=col, marker=mk_map[m],
                     alpha=0.90, edgecolor="white", lw=0.6, zorder=4)
        dx, dy = offs_c[m]
        ha_d = "center" if dx == 0 else ("right" if dx < 0 else "left")
        ax_c.annotate(MODEL_SHORT[m], (xv, yv), xytext=(dx, dy), textcoords="offset points",
                      ha=ha_d, va="center", fontsize=7.0, fontweight="bold", color=INK)
    # Compact family legend matching Neidlinger Fig. 3C
    fam_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=5.8, label=k)
        for k, c in fam_col.items()
    ]
    ax_c.legend(handles=fam_handles, loc="upper left", frameon=True, facecolor="white",
                edgecolor="#D0CAD4", fontsize=6.7, handletextpad=0.3, borderpad=0.3)
    ax_c.set_xlim(0, 94); ax_c.set_ylim(-8, 108)
    ax_c.set_xticks([0, 20, 40, 60, 80]); ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Lean-151 Mod10 Dice (3-shot, %)", fontsize=8.8)
    ax_c.set_ylabel("Valid absent-target rejection (%)", fontsize=8.8)
    ax_c.set_title("Delineation–rejection trade-off", fontsize=9.8, pad=5)
    style_neidlinger_scatter(ax_c)

    # D (Mid-Right — 1:1 Neidlinger Fig. 3D exact 3-tone plum bars): Few-shot scaling & 5-fold SD
    tag(fig, 0.676, 0.614, "D")
    ax_d = fig.add_axes([0.718, 0.360, 0.272, 0.244])
    xd = np.arange(len(order_s))
    wd = 0.265
    v5 = [T3[m][5]["mod10"] for m in order_s]
    v3 = [T3[m][3]["mod10"] for m in order_s]
    v1 = [T3[m][1]["mod10"] for m in order_s]
    sd1 = [STAB.get(m, 0.0) for m in order_s]
    # Neidlinger Fig. 3D exact 3-tone plum order: darkest on left -> medium -> light lavender
    ax_d.bar(xd - wd, v5, width=wd, color=PLUM_DEEP, ec="white", lw=0.3, label="5-shot", zorder=3)
    ax_d.bar(xd,      v3, width=wd, color=PLUM_MID,  ec="white", lw=0.3, label="3-shot", zorder=3)
    ax_d.bar(xd + wd, v1, width=wd, color=PLUM_SOFT, ec="white", lw=0.3, label="1-shot (±SD)", zorder=3)
    ax_d.errorbar(xd + wd, v1, yerr=sd1, fmt="none", ecolor=INK, elinewidth=0.70, capsize=1.3, zorder=4)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([MODEL_SHORT[m] + ("†" if m == NANO else "") for m in order_s],
                         rotation=42, ha="right", fontsize=7.2)
    ax_d.set_ylabel("Mod10 Dice (%)", fontsize=8.8)
    ax_d.set_ylim(0, 96); ax_d.set_yticks([0, 20, 40, 60, 80])
    ax_d.set_title("Few-shot scaling & 5-fold stability (†4 tgts)", fontsize=9.6, pad=5)
    style_neidlinger_scatter(ax_d)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0CAD4", fontsize=7.2)

    # --- Row 3 (Panel E — 1:1 Neidlinger Fig. 3E): Three White-Box Narrow Violin Panels ---
    tag(fig, 0.004, 0.280, "E")
    for idx_sh, (sh_k, sh_tit) in enumerate([
        (5, "Five-shot Dice across 43 targets"),
        (3, "Three-shot Dice across 43 targets"),
        (1, "One-shot Dice across 43 targets"),
    ]):
        ax_e = fig.add_axes([0.056 + idx_sh * 0.326, 0.068, 0.282, 0.200])
        vlist = [[T3[m][sh_k]["tgt"][tid] for tid in tids_43] for m in order_s]
        parts = ax_e.violinplot(vlist, positions=np.arange(len(order_s)), widths=0.78,
                                showmeans=False, showmedians=False, showextrema=False)
        for j, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(VIOLIN_SPECTRUM[j])
            pc.set_edgecolor(INK)
            pc.set_alpha(0.88)
            pc.set_linewidth(0.55)
            arr = np.asarray(vlist[j])
            q1, med, q3 = np.percentile(arr, [25, 50, 75])
            ax_e.vlines(j, np.percentile(arr, 5), np.percentile(arr, 95), color=INK, lw=0.75, zorder=3)
            if q3 > q1:
                ax_e.add_patch(mpatches.Rectangle((j - 0.14, q1), 0.28, q3 - q1,
                                              fc="white", ec=INK, lw=0.65, zorder=4))
            ax_e.hlines(med, j - 0.14, j + 0.14, color=INK, lw=1.25, zorder=5)
        ax_e.set_xticks(np.arange(len(order_s)))
        ax_e.set_xticklabels(short_names(order_s), rotation=42, ha="right", fontsize=7.3)
        ax_e.set_ylim(-3, 105); ax_e.set_yticks([0, 25, 50, 75, 100])
        if idx_sh == 0:
            ax_e.set_ylabel("Target Dice (%)", fontsize=9.0)
        ax_e.set_title(sh_tit, fontsize=9.6, pad=4)
        style_neidlinger_scatter(ax_e)

    save_fig(fig, "fig4_drivers_and_scaling")


# ==============================================================================
# Figure 5. Agreement and diagnostic comparisons.
# ==============================================================================
def fig5_agreement_and_diagnostics():
    fig = plt.figure(figsize=(13.4, 13.8))

    # ==========================================================================
    # ROW 1 (TOP 43%): 1:1 NEIDLINGER FIG. 4B & 4C AGREEMENT MATRICES
    # ==========================================================================
    tag(fig, 0.004, 0.976, "A")
    m_desc = sorted(S, key=lambda m: T3[m][3]["mod10"], reverse=True)
    tids_43 = [t[0] for t in TARGETS_43]
    vecs = {m: np.array([T3[m][3]["tgt"].get(tid, 0.0) for tid in tids_43]) for m in m_desc}
    K = len(m_desc)
    corr_mat = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(i):
            corr_mat[i, j], _ = stats.spearmanr(vecs[m_desc[i]], vecs[m_desc[j]])

    ax_a = fig.add_axes([0.072, 0.618, 0.368, 0.338])
    cmap_tri = NEIDLINGER_DEEP_CMAP.copy()
    cmap_tri.set_bad("white")
    im_a = ax_a.imshow(corr_mat, cmap=cmap_tri, vmin=0.0, vmax=1.0, aspect="auto")
    ax_a.set_xticks(range(K))
    ax_a.set_xticklabels(short_names(m_desc), rotation=42, ha="right", fontsize=7.6)
    ax_a.set_yticks(range(K))
    ax_a.set_yticklabels(short_names(m_desc), fontsize=7.6)
    ptitle(fig, 0.256, 0.978, "Cross-system target ranking agreement (Spearman ρ, 43 targets)", 10.2)
    for i in range(K):
        for j in range(i):
            val = corr_mat[i, j]
            ax_a.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.9,
                      color="white" if val > 0.44 else INK)
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_a.spines[sp].set_color("#222222"); ax_a.spines[sp].set_linewidth(0.75)
    cax_a = fig.add_axes([0.452, 0.640, 0.013, 0.300])
    cb_a = plt.colorbar(im_a, cax=cax_a)
    cb_a.set_label("Spearman ρ", fontsize=8.4, color=INK, labelpad=3)
    cb_a.ax.tick_params(labelsize=7.8, colors=INK)
    cb_a.outline.set_visible(False)

    # Panel B (Top-Right): 2x3 Task-Specific Cross-Model Lower-Triangular Grid
    tag(fig, 0.514, 0.976, "B")
    ptitle(fig, 0.774, 0.978, "Within-task cross-model agreement across six ICL tasks (1-shot)", 10.2)
    task_specs = [
        ("Symbol map",     "98 queries"),
        ("Label conflict", "50 queries"),
        ("Box grounding",  "33 queries"),
        ("Target switch",  "20 requests"),
        ("Delineation",    "43 targets"),
        ("Neg. rejection", "32 slices"),
    ]
    for n, (tlbl, sub) in enumerate(task_specs):
        col_i, row_i = n % 3, n // 3
        xb = 0.578 + col_i * 0.140
        yb = 0.808 - row_i * 0.168
        ax_t = fig.add_axes([xb, yb, 0.114, 0.122])
        def vals_m(m):
            if n == 4:
                return [X[m]["shots"]["1"]["tgt"][r[0]] for r in TARGETS_43]
            return P["agreement"][m][min(n, 4)]
        A = np.full((6, 6), np.nan)
        na_cells = []
        for i in range(6):
            for j in range(i):
                v1, v2 = vals_m(V[i]), vals_m(V[j])
                if np.std(v1) and np.std(v2):
                    A[i, j] = stats.spearmanr(v1, v2)[0]
                else:
                    na_cells.append((i - 1, j))
        draw_heat(ax_t, A[1:, :5], short_names(V)[1:], short_names(V)[:5],
                  div=True, limit=1.0, turn=38, fmt=".2f", fs=7.0, cell_fs=6.5, show_x=(row_i == 1))
        if col_i > 0:
            ax_t.set_yticklabels([])
        for (ri, ci) in na_cells:
            ax_t.add_patch(mpatches.Rectangle((ci - 0.5, ri - 0.5), 1, 1, fc="#E5E0E8", ec="white", lw=0.7, zorder=3))
            ax_t.text(ci, ri, "n.a.", fontsize=6.2, ha="center", va="center", color=INK, zorder=4)
        for i in range(5):
            for j in range(i + 1, 5):
                ax_t.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec="white", zorder=3))
        ax_t.set_title(f"{tlbl} ({sub})", fontsize=7.8, fontweight="bold", pad=3, color=INK)

    cb_b = fig.colorbar(ScalarMappable(norm=Normalize(-1, 1), cmap=NEIDLINGER_DIV_CMAP),
                        cax=fig.add_axes([0.630, 0.578, 0.290, 0.011]), orientation="horizontal")
    cb_b.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb_b.ax.tick_params(labelsize=7.6, colors=INK)
    cb_b.set_label("Within-task Spearman ρ", fontsize=8.2, color=INK, labelpad=2)
    cb_b.outline.set_visible(False)

    # ==========================================================================
    # ROW 2 (MID 24%): STANDARD CNS DIAGNOSTICS (STAGE II INTERFACES + STAGE I BARCODE)
    # ==========================================================================
    # C (Mid-Left): Standard CNS Grouped Bar Chart — Qwen8B+SAM2.1 cross-shot + Matched 3s Wilcoxon
    tag(fig, 0.004, 0.520, "C")
    ax_c1 = fig.add_axes([0.056, 0.340, 0.165, 0.165])
    shs = ["0", "1", "3", "5"]
    x_s = np.arange(len(shs))
    w_s = 0.35
    q8 = [X["qwen3-vl-8b"]["shots"][k]["mod10"] for k in shs]
    qs = [X["qwen3-vl-8b-sam2.1"]["shots"][k]["mod10"] for k in shs]
    ax_c1.bar(x_s - w_s / 2, q8, w_s, color=CRIMSON,   ec="white", lw=0.4, label="Direct poly", zorder=3)
    ax_c1.bar(x_s + w_s / 2, qs, w_s, color=TEAL_DEEP, ec="white", lw=0.4, label="+ SAM2.1", zorder=3)
    for k in range(len(shs)):
        ax_c1.text(k - w_s / 2, q8[k] + 0.8, f"{q8[k]:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK)
        ax_c1.text(k + w_s / 2, qs[k] + 0.8, f"{qs[k]:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=TEAL_DEEP)
    add_sig_bracket(ax_c1, 3 - w_s / 2, 3 + w_s / 2, 36.2, 1.5, f"+{qs[3]-q8[3]:.2f} pp", fs=7.0)
    ax_c1.set_xticks(x_s); ax_c1.set_xticklabels(["0s", "1s", "3s", "5s"], fontsize=8.0)
    ax_c1.set_ylabel("Mod10 Dice (%)", fontsize=8.6)
    ax_c1.set_ylim(0, 48); ax_c1.set_yticks([0, 15, 30, 45])
    ax_c1.set_title("Qwen-8B + SAM2.1", fontsize=9.2, pad=5)
    style_clean_bar(ax_c1)
    ax_c1.legend(loc="upper left", frameon=False, fontsize=7.0, handlelength=1.1)

    ax_c2 = fig.add_axes([0.258, 0.340, 0.215, 0.165])
    # Matched 3-shot paired Mod10 comparisons (exact modality-level Wilcoxon signed-rank + Holm) + 1->3s Mask Switching drop
    def _exact_mod_wilcoxon(m_a, m_b):
        diffs = [X[m_b]["shots"]["3"]["mod"][k] - X[m_a]["shots"]["3"]["mod"][k] for k in sorted(X[m_a]["shots"]["3"]["mod"])]
        nz = [d for d in diffs if abs(d) > 1e-12]
        if not nz:
            return 1.0
        return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)

    raw_ps = [
        _exact_mod_wilcoxon("qwen3-vl-8b", "qwen3-vl-8b-sam2.1"),
        _exact_mod_wilcoxon(NANO, "gemini-4-neon"),
        _exact_mod_wilcoxon("universeg", "seggpt"),
    ]
    order_p = np.argsort(raw_ps)
    adj_ps = [0.0] * len(raw_ps)
    running = 0.0
    for rank, idx in enumerate(order_p):
        running = max(running, min(1.0, raw_ps[idx] * (len(raw_ps) - rank)))
        adj_ps[idx] = running

    nb_sw = np.array(P["switch"][NANO], dtype=float)
    nb_s1 = int((nb_sw[:, 0].min(axis=1) > 0).sum())
    nb_s3 = int((nb_sw[:, 1].min(axis=1) > 0).sum())
    nb_delta = nb_s3 - nb_s1
    nb_lbl = f"−{abs(nb_delta)}/{len(nb_sw)}" if nb_delta < 0 else f"+{nb_delta}/{len(nb_sw)}"

    pairs_c2 = [
        ("Qwen8B\nvs +SAM",  X["qwen3-vl-8b"]["shots"]["3"]["mod10"], X["qwen3-vl-8b-sam2.1"]["shots"]["3"]["mod10"], f"{adj_ps[0]:.4f}"),
        ("NanoBan3\nvs Gem4", X[NANO]["shots"]["3"]["mod10"], X["gemini-4-neon"]["shots"]["3"]["mod10"], f"{adj_ps[1]:.4f}"),
        ("UniverSeg\nvs SegGPT", X["universeg"]["shots"]["3"]["mod10"], X["seggpt"]["shots"]["3"]["mod10"], f"{adj_ps[2]:.4f}"),
        ("NB3 Sw\n1s→3s",    100.0 * nb_s1 / len(nb_sw), 100.0 * nb_s3 / len(nb_sw), nb_lbl),
    ]
    x_p = np.arange(len(pairs_c2))
    v_left  = [p[1] for p in pairs_c2]
    v_right = [p[2] for p in pairs_c2]
    ax_c2.bar(x_p - 0.18, v_left,  0.34, color=PLUM_SOFT, ec="white", lw=0.4, label="Baseline / 1s", zorder=3)
    ax_c2.bar(x_p + 0.18, v_right, 0.34, color=PLUM_DEEP, ec="white", lw=0.4, label="Paired / 3s", zorder=3)
    for k, (_, vl, vr, sig) in enumerate(pairs_c2):
        ax_c2.text(k - 0.18, vl + 1.2, f"{vl:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
        ax_c2.text(k + 0.18, vr + 1.2, f"{vr:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
        add_sig_bracket(ax_c2, k - 0.18, k + 0.18, max(vl, vr) + 8.5, 2.2, sig, fs=7.0)
    ax_c2.set_xticks(x_p); ax_c2.set_xticklabels([p[0] for p in pairs_c2], fontsize=7.0)
    ax_c2.set_ylabel("Dice / BiDir switch (%)", fontsize=8.4)
    ax_c2.set_ylim(0, 108); ax_c2.set_yticks([0, 25, 50, 75, 100])
    ax_c2.set_title("Holm-adjusted p and switch change", fontsize=9.2, pad=5)
    style_clean_bar(ax_c2)
    ax_c2.legend(loc="upper left", frameon=False, fontsize=6.8, ncol=2, columnspacing=0.6, handlelength=1.0)

    # D (Mid-Right): Standard CNS Grouped Vertical Bar Chart — Stage I 50-Query Label Rules
    tag(fig, 0.494, 0.520, "D")
    ax_d = fig.add_axes([0.542, 0.340, 0.448, 0.165])
    x_d = np.arange(len(V))
    bw_d = 0.255
    for idx_k, (rk, rl, rc) in enumerate([
        ("std2", "Standard labels",   NAVY_DEEP),
        ("rm2",  "Arbitrary symbols", PLUM_DEEP),
        ("flip", "Label conflict",    CRIMSON),
    ]):
        vs = [R[m][rk] for m in V]
        bars = ax_d.bar(x_d + (idx_k - 1) * bw_d, vs, width=bw_d, color=rc, ec="white", lw=0.45, label=rl, zorder=3)
        for rect, v in zip(bars, vs):
            ax_d.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}",
                      ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK)
    # Highlight the dramatic Qwen-8B conflict cliff (-42.5 pp from symbol to conflict)
    add_sig_bracket(ax_d, 4, 4 + bw_d, 78.5, 2.2, "−42.5 pp", fs=6.8)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(short_names(V), rotation=20, ha="right", fontsize=7.6)
    ax_d.set_ylabel("Macro accuracy (%)", fontsize=8.4)
    ax_d.set_ylim(0, 108); ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_title("Matched 50 queries under three label rules (1-shot)", fontsize=9.4, pad=5)
    style_clean_bar(ax_d)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False,
                fontsize=7.2, columnspacing=0.9, handlelength=1.1)

    # ==========================================================================
    # ROW 3 (BOTTOM 28%): UNIFIED C-STYLE GROUPED BARS (E, F) + VIOLINS (G)
    # ==========================================================================
    # E (Bottom-Left): Standard CNS Grouped Bar — Stage III Modality-Stratified Valid Rejection (3-shot)
    tag(fig, 0.004, 0.268, "E")
    ax_e = fig.add_axes([0.056, 0.068, 0.345, 0.185])
    e_mods = ["gemini-4-neon", "gpt-6.3-astra", "qwen3-vl-32b", "qwen3-vl-8b", "sage-s2.1-flash", "gpt-image-2.6-sunburst"]
    e_tgts = [
        ("word_liver",                  "CT liver",  PLUM_DEEP),
        ("flare_organ_liver",           "MR liver",  PLUM_MID),
        ("msd_brain_tumor_whole_tumor", "MR tumor",  NAVY_DEEP),
        ("flare_organ_pet_liver",       "PET liver", CRIMSON),
    ]
    x_e = np.arange(len(e_mods))
    bw_e = 0.195
    for idx_t, (tk, tl, tc) in enumerate(e_tgts):
        vs = [100.0 * sum(p[1] == "R" for p in P["negative"][m][tk]) / 8.0 for m in e_mods]
        ax_e.bar(x_e + (idx_t - 1.5) * bw_e, vs, width=bw_e, color=tc, ec="white", lw=0.35, label=tl, zorder=3)
    ax_e.set_xticks(x_e)
    ax_e.set_xticklabels(short_names(e_mods), rotation=24, ha="right", fontsize=7.4)
    ax_e.set_ylabel("Valid rejection (%)", fontsize=8.4)
    ax_e.set_ylim(0, 122); ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_title("Valid rejection by negative cohort (3-shot, n=8 each)", fontsize=9.2, pad=5)
    style_clean_bar(ax_e)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.50, 1.01), ncol=4, frameon=False,
                fontsize=6.8, columnspacing=0.65, handlelength=1.0)

    # F (Bottom-Center): Standard CNS Grouped Bar — Legacy Specificity vs Valid Rejection & Invalid Rate (3s)
    tag(fig, 0.418, 0.268, "F")
    ax_f = fig.add_axes([0.464, 0.068, 0.252, 0.185])
    f_mods = ["gemini-4-neon", "gpt-6.3-astra", "qwen3-vl-32b", "qwen3-vl-8b", "medgemma-2-e4b"]
    x_f = np.arange(len(f_mods))
    bw_f = 0.255
    spec_f = [100.0 * (32 - R[m]["neg3"]["h"]) / 32.0 for m in f_mods]
    vrr_f  = [100.0 * R[m]["neg3"]["correct"] / 32.0 for m in f_mods]
    inv_f  = [100.0 * R[m]["neg3"]["bad"] / 32.0 for m in f_mods]
    for offset, vs, lbl, col in [
        (-bw_f, spec_f, "Legacy Spec", SLATE_MID),
        (0.0,   vrr_f,  "Valid Rej.",  PLUM_DEEP),
        (+bw_f, inv_f,  "Invalid (U)", CRIMSON),
    ]:
        bars = ax_f.bar(x_f + offset, vs, width=bw_f, color=col, ec="white", lw=0.35, label=lbl, zorder=3)
        for rect, v in zip(bars, vs):
            if v >= 5.0:
                ax_f.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.0f}",
                          ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=INK)
    # Inflation brackets on Qwen-8B (+28.1 pp) and MedGemma2 (+53.1 pp)
    add_sig_bracket(ax_f, 3 - bw_f, 3, 102.5, 2.2, "+28 pp", fs=6.4)
    add_sig_bracket(ax_f, 4 - bw_f, 4,  61.0, 2.2, "+53 pp", fs=6.4)
    ax_f.set_xticks(x_f)
    ax_f.set_xticklabels(short_names(f_mods), rotation=24, ha="right", fontsize=7.3)
    ax_f.set_ylabel("Negative slices (%)", fontsize=8.4)
    ax_f.set_ylim(0, 126); ax_f.set_yticks([0, 25, 50, 75, 100])
    ax_f.set_title("Invalid outputs inflate legacy specificity (3s)", fontsize=9.0, pad=5)
    style_clean_bar(ax_f)
    ax_f.legend(loc="upper center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
                fontsize=6.6, columnspacing=0.6, handlelength=0.95)

    # G (Bottom-Right): Standard CNS White-Box Violin Plot — False Foreground Area + Spec vs VRR
    tag(fig, 0.732, 0.268, "G")
    ax_g = fig.add_axes([0.768, 0.068, 0.224, 0.185])
    order_neg = [
        "gpt-6.3-astra", "gemini-4-neon", "qwen3-vl-8b", "sage-s2.1-flash",
        "qwen3-vl-32b", "universeg", "seggpt", "medgemma-2-e4b", "gpt-image-2.6-sunburst",
    ]
    v_col_g = [PLUM_DEEP, PLUM_DEEP, NAVY_DEEP, SLATE_MID, NAVY_DEEP, TEAL_DEEP, TEAL_DEEP, "#7A4C86", CRIMSON]
    xs_g = np.arange(len(order_neg))
    for i, m in enumerate(order_neg):
        arr = np.array(X[m]["negative"]["fp"], dtype=float)
        if np.ptp(arr) > 0:
            vp = ax_g.violinplot([arr], positions=[i], widths=0.72,
                                 showmeans=False, showmedians=False, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor(v_col_g[i]); b.set_edgecolor(INK); b.set_alpha(0.75); b.set_linewidth(0.55)
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        ax_g.vlines(i, arr.min(), arr.max(), color=INK, lw=0.75, zorder=3)
        if q3 > q1:
            ax_g.add_patch(mpatches.Rectangle((i - 0.14, q1), 0.28, q3 - q1,
                                          fc="white", ec=INK, lw=0.65, zorder=4))
        ax_g.hlines(med, i - 0.14, i + 0.14, color=INK, lw=1.2, zorder=5)
        spec_v = 100.0 * (32 - R[m]["neg3"]["h"]) / 32.0
        vrr_v  = 100.0 * R[m]["neg3"]["correct"] / 32.0
        # Show Spec / VRR stacked cleanly beneath y=0 (highlights 97/69 for Qwen-8B and 53/0 for MedGemma2)
        col_txt = CRIMSON if abs(spec_v - vrr_v) > 5 else INK
        ax_g.text(i, -4.5, f"{spec_v:.0f}/{vrr_v:.0f}", ha="center", va="top",
                  fontsize=5.3, fontweight="bold", color=col_txt)
    ax_g.axhline(0, color="#666070", lw=0.7, ls="--")
    add_sig_bracket(ax_g, 0, 6, 42.0, 1.5, "p < 0.0001", fs=7.2)
    ax_g.set_xticks(xs_g)
    ax_g.set_xticklabels(short_names(order_neg), rotation=42, ha="right", fontsize=6.9)
    ax_g.set_ylabel("FP area (% slice)", fontsize=8.4)
    ax_g.set_ylim(-11.5, 51); ax_g.set_yticks([0, 10, 20, 30, 40, 50])
    ax_g.set_title("FP area (3s; Spec/VRR % below)", fontsize=9.0, pad=5)
    style_neidlinger_scatter(ax_g)

    save_fig(fig, "fig5_agreement_and_diagnostics")


if __name__ == "__main__":
    fig2_benchmark_synthesis()
    print("Generated CNS6 Fig 2: fig2_benchmark_synthesis")
    fig4_drivers_and_scaling()
    print("Generated CNS6 Fig 4: fig4_drivers_and_scaling")
    fig5_agreement_and_diagnostics()
    print("Generated CNS6 Fig 5: fig5_agreement_and_diagnostics")
