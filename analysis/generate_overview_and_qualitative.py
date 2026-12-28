"""Render the published overview and qualitative galleries from supplied assets."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from PIL import Image
from scipy import stats

# ==============================================================================
# 1. MODERN NATURE / CNS PALETTE & PURE TIMES NEW ROMAN TYPOGRAPHY
# ==============================================================================
PLUM_DARK   = "#4B2C5E"  # Primary frontier / adherence
BERRY_MID   = "#96406E"  # Secondary / pixel gen / 3-shot
ROSE_WARM   = "#C86478"  # Conflict prior / false foreground
BLUSH_SOFT  = "#E7CED7"  # Soft lilac fill
TEAL_DEEP   = "#346888"  # Steel-teal accent / GPT-6.3
SLATE_LIGHT = "#7FA6BE"  # Soft slate-blue / 1-shot / invalid
SAGE_TEAL   = "#4D8B86"  # SAM2.1 / muted sage accent
MAUVE_GREY  = "#9B8DA3"  # Neutral / open VLM
PANEL_BG    = "#F6F7F9"  # Clean Nature-family subtle grey plot background
INK         = "#111111"
MUTED       = "#111111"

NEIDLINGER_PLUM_CMAP = LinearSegmentedColormap.from_list(
    "neidlinger_plum", ["#F6F2F6", "#DBB8CE", "#AD6793", "#76356C", "#3D1D4E"]
)
NEIDLINGER_DIV_CMAP = LinearSegmentedColormap.from_list(
    "neidlinger_div", ["#2E6785", "#86B3C9", "#F9F7F8", "#D4849A", "#8E2952"]
)

MOD_COLOR = {
    "CT":         "#346888",
    "MR":         "#5A88A5",
    "PET":        "#86AEC4",
    "OCT":        "#A6C1D1",
    "Fundus":     "#6A4C7D",
    "X-ray":      "#896B9B",
    "Ultrasound": "#A68CB6",
    "Dermoscopy": "#B6738E",
    "Endoscopy":  "#CA8CA1",
    "Pathology":  "#705580",
}

MODEL_ORDER = [
    ("gemini-4-neon",          "Gemini 4 Neon",    "Gemini 4",     "B. Frontier VLM"),
    ("gpt-6.3-astra",          "GPT-6.3 Astra",    "GPT-6.3",      "B. Frontier VLM"),
    ("gemini-nano-banana-3",   "Nano Banana 3",    "NanoBan3",     "A. Image Gen"),
    ("seggpt",                 "SegGPT",           "SegGPT",       "C. Visual ICL"),
    ("universeg",              "UniverSeg",        "UniverSeg",    "C. Visual ICL"),
    ("gpt-image-2.6-sunburst", "GPT-Image-2.6",    "GPT-Img2.6",   "A. Image Gen"),
    ("qwen3.8-27b",            "Qwen3.8-27B*",     "Qwen3.8*",     "B*. Free VLM"),
    ("sage-s2.1-flash",        "Sage-S2.1-Flash*", "Sage-S2.1*",   "B*. Free VLM"),
    ("qwen3-vl-8b-sam2.1",     "Qwen8B+SAM2.1",    "Qwen8+SAM",    "D. VLM+SAM"),
    ("medgemma-2-e4b",         "MedGemma 2 E4B",   "MedGemma2",    "B. Open VLM"),
    ("qwen-image-edit-2511",   "Qwen-Image-Edit",  "Qwen-Edit",    "A. Image Gen"),
    ("qwen3-vl-32b",           "Qwen3-VL-32B",     "Qwen-32B",     "B. Open VLM"),
    ("qwen3-vl-8b",            "Qwen3-VL-8B",      "Qwen-8B",      "B. Open VLM"),
]
MODEL_LABEL = {k: l for k, l, _, _ in MODEL_ORDER}
MODEL_SHORT = {k: s for k, _, s, _ in MODEL_ORDER}
MODEL_GROUP = {k: g for k, _, _, g in MODEL_ORDER}

MODEL_COLOR = {
    "gemini-4-neon":          PLUM_DARK,
    "gpt-6.3-astra":          TEAL_DEEP,
    "gemini-nano-banana-3":   "#A83B68",
    "seggpt":                 "#7E5A9B",
    "universeg":              "#B185B8",
    "gpt-image-2.6-sunburst": "#CE798B",
    "qwen3.8-27b":            "#648DA8",
    "sage-s2.1-flash":        SLATE_LIGHT,
    "qwen3-vl-8b-sam2.1":     SAGE_TEAL,
    "medgemma-2-e4b":         MAUVE_GREY,
    "qwen-image-edit-2511":   "#DFAAB7",
    "qwen3-vl-32b":           BERRY_MID,
    "qwen3-vl-8b":            ROSE_WARM,
}

SHORT_TARGET = {
    "msd_pancrease_pancreas": "Pancreas",
    "msd_pancrease_pancreas_cancer": "Panc. Tumor",
    "word_liver": "Liver",
    "word_spleen": "Spleen",
    "word_left_kidney": "Kidney-L",
    "word_right_kidney": "Kidney-R",
    "word_stomach": "Stomach",
    "word_intestine": "Intestine",
    "word_bladder": "Bladder",
    "word_head_of_femur_l": "Femur-L",
    "word_head_of_femur_r": "Femur-R",
    "flare_organ_liver": "Liver",
    "flare_organ_spleen": "Spleen",
    "flare_organ_left_kidney": "Kidney-L",
    "flare_organ_right_kidney": "Kidney-R",
    "flare_organ_pancreas": "Pancreas",
    "flare_organ_stomach": "Stomach",
    "msd_brain_tumor_whole_tumor": "Brain-WT",
    "msd_brain_tumor_tumor_core": "Brain-TC",
    "msd_brain_tumor_enhancing_tumor": "Brain-ET",
    "msd_cardiac_heart": "Heart",
    "msd_prostate_whole_prostate": "Prostate",
    "flare_organ_pet_liver": "Liver",
    "flare_organ_pet_spleen": "Spleen",
    "flare_organ_pet_left_kidney": "Kidney-L",
    "flare_organ_pet_right_kidney": "Kidney-R",
    "psma_fdg_lesion_fdg_tumor": "FDG Lesion",
    "psma_fdg_lesion_psma_tumor": "PSMA Lesion",
    "fives_vessel": "Ret. Vessel",
    "refuge_optic_disc": "Optic Disc",
    "refuge_optic_cup": "Optic Cup",
    "duke_DME_fluid_1": "DME Fluid-1",
    "duke_DME_fluid_2": "DME Fluid-2",
    "retouch_multiple_fluids": "Ret. Fluid",
    "isic2017_bn_benign_nevus": "Ben. Nevus",
    "isic2017_mel_melanoma": "Melanoma",
    "isic2017_sk_seborrheic_keratosis": "Seb. Ker.",
    "shenzhen_lung": "Lung Field",
    "PandentalMSBench_mandible": "Mandible",
    "kvasir_polyp": "Polyp",
    "camus_heart": "Heart",
    "glas_gland": "Glands (GlaS)",
    "monuseg_nuclei": "Nuclei (MoNuSeg)",
}

POLYGON_CEILING = [
    ("CT",     1.2,   99.72, 98.77, 96.90, 96.17),
    ("MR",     1.2,   99.49, 98.34, 96.38, 97.04),
    ("PET",    1.5,   99.55, 98.14, 96.64, 95.27),
    ("Fundus", 2.4,   86.15, 79.22, 76.22, 76.23),
    ("OCT",    8.4,   99.59, 98.41, 95.72, 61.41),
    ("Derm.",  1.0,   97.76, 95.89, 92.66, 95.90),
    ("X-ray",  1.5,   99.02, 97.54, 94.65, 83.68),
    ("Endo.",  34.2,  97.93, 96.97, 95.85, 97.00),
    ("US",     1.0,   99.55, 98.81, 97.20, 98.81),
    ("Path.",  238.8, 99.81, 63.19, 51.06, 23.91),
]

MOD_COUNTS = {
    "CT":         (205, 11),
    "MR":         (268, 11),
    "PET":        (250, 6),
    "Fundus":     (600, 3),
    "OCT":        (90,  3),
    "Dermoscopy": (600, 3),
    "X-ray":      (682, 2),
    "Endoscopy":  (999, 1),
    "Ultrasound": (900, 1),
    "Pathology":  (35,  2),
}

# Pure Times New Roman setup
fontdir = Path(os.environ.get("MEDICL_FONT_DIR", "/System/Library/Fonts/Supplemental"))
for fp in fontdir.glob("Times New Roman*.ttf"):
    font_manager.fontManager.addfont(str(fp))
font_manager.findfont("Times New Roman", fallback_to_default=False)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.3,
    "figure.dpi": 150,
    "savefig.dpi": 320,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "medicl_cns",
})

# ==============================================================================
# 2. LOAD VERIFIED DATA ASSETS
# ==============================================================================
HERE = Path(__file__).resolve().parent
FIGS_DIR = HERE.parent / "figures"
FIGS_DIR.mkdir(exist_ok=True)


def read_json(name: str):
    return json.loads((HERE / name).read_text())


PLOTDATA = read_json("plotdata.json")
D = PLOTDATA["scores"]
EX = PLOTDATA["examples"]
TARGETS_43 = PLOTDATA["info"]
R = read_json("reanalysis.json")["raw"]
M = read_json("mask_results.json")
SUP = read_json("supplement.json")
X = SUP["scores"]
P = read_json("paired.json")
PATHO_PAIRS = read_json("pathology_pairs.json")

V = [M["keys"][k] for k in M["vlms"]]
S = list(MODEL_LABEL)
N_NEG = V + ["seggpt", "universeg", "gpt-image-2.6-sunburst"]
NANO = "gemini-nano-banana-3"

MASK_CTRL = {
    m: M["mask_controls"][MODEL_LABEL[m].replace("Qwen8B+SAM2.1", "Qwen3-VL-8B+SAM2.1")]
    for m in S
}
MODALITIES_ALL_10 = [
    "CT", "MR", "PET", "Fundus", "OCT",
    "Dermoscopy", "X-ray", "Endoscopy", "Ultrasound", "Pathology",
]
MOD_SHORT_10 = ["CT", "MR", "PET", "Fundus", "OCT", "Derm.", "X-ray", "Endo.", "US", "Path."]
T3 = {k: {int(sh): v for sh, v in t["shots"].items()} for k, t in X.items()}
STAB = {m: float(np.mean(list(v["sd"].values()))) for m, v in X.items()}
T4A = {
    m: {
        "spec": 100.0 * (1.0 - R[m]["neg3"]["h"] / 32.0),
        "fp": R[m]["neg3"]["fp"],
        "fp_list": X[m]["negative"]["fp"],
    }
    for m in N_NEG
}


def short_names(mods):
    return [MODEL_SHORT[m] for m in mods]


def conditional_counts(m, key):
    vals = [X[m]["labels"][k][key] for k in ["Dermoscopy", "Pathology"]]
    return [sum(t[k] for t in vals) for k in ("n", "follow", "prior")]


# ==============================================================================
# 3. MODERN NATURE / CNS STYLING PRIMITIVES
# ==============================================================================
def style_nature_panel(ax, grid_axis: str = "y", bg: str = PANEL_BG):
    """Nature Biotechnology / npj Digital Medicine clean soft-grey panel with white grid."""
    ax.set_facecolor(bg)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#C9C5CE")
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(axis="both", colors="#2B2630", length=3.2, width=0.75)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color="white", lw=1.05, zorder=0)
        ax.set_axisbelow(True)


def tag(fig, x: float, y: float, letter: str, fs: float = 15.0):
    fig.text(x, y, letter, transform=fig.transFigure, fontweight="bold",
             fontsize=fs, va="bottom", ha="left", color="#111111")


def ptitle(fig, x: float, y: float, text: str, fs: float = 11.4, color: str = INK):
    fig.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=color)


def add_sig_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fs: float = 9.4):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="#2D2832", lw=0.85, zorder=5)
    ax.text(0.5 * (x1 + x2), y + h + 0.6, text, ha="center", va="bottom",
            fontsize=fs, fontweight="bold", color="#222222")


def save_fig(fig, name: str):
    out_dir = os.getenv("MEDICL_FIGURE_EXPORT")
    if out_dir:
        q = Path(out_dir)
        q.mkdir(exist_ok=True, parents=True)
        fig.savefig(q / f"{name}.svg", bbox_inches="tight", pad_inches=0.07, metadata={"Date": None})
        fig.savefig(q / f"{name}.png", bbox_inches="tight", pad_inches=0.07, dpi=320)
    fig.savefig(FIGS_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.07,
                metadata={"Title": name, "Creator": "MedICL-Bench"})
    plt.close(fig)


def draw_heat(ax, mat, row_lbls, col_lbls, title="", fs=9.8, turn=0, top=False,
              fmt=".1f", limit=100.0, div=False, show_x=True, bold_rowmax=False,
              signed=False, cell_fs=None):
    mat = np.asarray(mat, dtype=float)
    cm = (NEIDLINGER_DIV_CMAP if div else NEIDLINGER_PLUM_CMAP).copy()
    cm.set_bad("#EFECEF")
    im = ax.imshow(mat, cmap=cm, vmin=-limit if div else 0.0, vmax=limit, aspect="auto")
    if top:
        ax.xaxis.tick_top()
    ax.set_xticks(range(len(col_lbls)))
    ax.set_xticklabels(col_lbls if show_x else [], rotation=turn,
                       ha=("left" if top else "right") if turn else "center", fontsize=fs)
    ax.tick_params(which="both", length=0, pad=4)
    ax.set_yticks(range(len(row_lbls)))
    ax.set_yticklabels(row_lbls, fontsize=fs)
    ax.set_xticks(np.arange(-0.5, len(col_lbls), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_lbls), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.05)
    ax.tick_params(which="minor", bottom=False, top=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cfs = cell_fs if cell_fs is not None else fs
    for i in range(mat.shape[0]):
        row_max = np.nanmax(mat[i]) if bold_rowmax and not np.all(np.isnan(mat[i])) else None
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue
            prec = int(fmt.split(".")[1][0])
            dec = Decimal(str(round(float(v), 9))).quantize(Decimal(1).scaleb(-prec), rounding=ROUND_HALF_UP)
            val = format(dec, f"+{fmt}" if signed else fmt)
            if val in ("-0.00", "-0.0", "-0", "+0.00", "+0.0", "+0"):
                val = val[1:]
            txt_col = "white" if abs(v) > 0.54 * limit else INK
            fw = "bold" if (bold_rowmax and row_max is not None and v == row_max) else "normal"
            ax.text(j, i, val, ha="center", va="center", fontsize=cfs, color=txt_col, fontweight=fw)
    if title:
        ax.set_title(title, pad=8, fontsize=11.0)
    return im


def draw_pic(ax, b64_img, boxes=(), kind="ref", score=None, subscore=None):
    im = Image.open(io.BytesIO(base64.b64decode(b64_img)))
    w, h = im.size
    ax.imshow(im)
    ec_map = {"ref": "#5CE1E6", "pred": "#F284A8", "support": "#FF4848"}
    for b in boxes:
        bx1, by1, bx2, by2 = np.array(b) * np.array([w - 1, h - 1, w - 1, h - 1]) / 1000.0
        ax.add_patch(mpatches.Rectangle(
            (bx1, by1), bx2 - bx1, by2 - by1, fill=False, edgecolor=ec_map[kind], lw=1.6
        ))
    if score is not None:
        ax.text(0.97, 0.96, score, transform=ax.transAxes, color="white", fontsize=9.0,
                fontweight="bold", va="top", ha="right",
                bbox=dict(facecolor="#1B1420", alpha=0.76, pad=1.2, edgecolor="none"))
    if subscore is not None:
        sc_txt, sc_col = subscore
        ax.text(0.97, 0.04, sc_txt, transform=ax.transAxes, color=sc_col, fontsize=8.8,
                fontweight="bold", va="bottom", ha="right",
                bbox=dict(facecolor="#1B1420", alpha=0.76, pad=1.2, edgecolor="none"))
    ax.set_axis_off()


def draw_donut(ax, outer, inner, cols, label, center, fs_lbl=8.0, fs_ctr=9.2):
    for vals, radius, width in [(outer, 1.02, 0.30), (inner, 0.70, 0.20)]:
        ax.pie(vals, radius=radius, colors=cols, startangle=90, counterclock=False,
               wedgeprops=dict(width=width, edgecolor="white", linewidth=0.85))
    ax.text(0, 0.12, label, ha="center", va="center", fontsize=fs_lbl, fontweight="bold", color=INK)
    ax.text(0, -0.17, center, ha="center", va="center", fontsize=fs_ctr, fontweight="bold", color=PLUM_DARK)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")


def draw_codeband(fig, x, y, w, h, seq, cs, labs, parts, fs_y=9.4, fs_top=9.8):
    ax = fig.add_axes([x, y, w, h])
    n = len(seq[0])
    ax.imshow(seq, cmap=ListedColormap(cs), aspect="auto",
              vmin=-0.5, vmax=len(cs) - 0.5, interpolation="nearest")
    ax.set_yticks(range(len(seq)))
    ax.set_yticklabels(labs, fontsize=fs_y)
    ax.tick_params(axis="both", length=0, pad=4)
    for k in range(len(seq) - 1):
        ax.axhline(k + 0.5, color="white", lw=1.25)
    for k in range(n - 1):
        ax.axvline(k + 0.5, color="white", lw=0.45)
    ticks, names, j = [], [], 0
    for name, count in parts:
        ticks.append(j + count / 2.0 - 0.5)
        names.append(name)
        j += count
        if j < n:
            ax.axvline(j - 0.5, lw=3.6, color="white")
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, fontsize=fs_top, fontweight="bold")
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


def flat_legend(fig, cols, labels, x, y, fs=9.6, ncol=None):
    fig.legend(
        handles=[mpatches.Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(cols, labels)],
        loc="center", bbox_to_anchor=(x, y), frameon=False, ncol=ncol or len(labels),
        fontsize=fs, columnspacing=1.5, handlelength=1.35,
    )


# ==============================================================================
# FIGURE 1: THREE-PART CNS OVERVIEW (NEIDLINGER NATURE BME 2025 STYLE)
# A: Clinical Dataset Overview (Sunburst + 10-Modality Images + Intensity Violins)
# B: Method & Evaluation Workflow (Lossless clinical scans + pure Times New Roman)
# C: Three-Stage Evaluation Metrics (2x3 mini-icons) + Decoupling Storyline Flow
# ==============================================================================
def fig1_atlas():
    fig = plt.figure(figsize=(12.6, 12.8))
    stats_data = SUP["intensity"]
    wf = read_json("workflow_assets.json")

    def b64_img(k):
        return Image.open(io.BytesIO(base64.b64decode(wf[k])))

    # ==========================================================================
    # PANEL A (Top, y: 0.560 -> 0.985): UNIFIED DATASET OVERVIEW
    # ==========================================================================
    tag(fig, 0.005, 0.972, "A", 15.5)

    # A-left: Three-ring Sunburst Taxonomy
    ax_sb = fig.add_axes([0.004, 0.555, 0.488, 0.435])
    ax_sb.set_aspect("equal")
    ax_sb.axis("off")

    mod_groups = defaultdict(list)
    for t in TARGETS_43:
        mod_groups[t[1]].append((t[2], t[0]))
    mod_sizes = [len(mod_groups[m]) for m in MODALITIES_ALL_10]
    mod_cols = [MOD_COLOR[m] for m in MODALITIES_ALL_10]
    wedges_in, _ = ax_sb.pie(
        mod_sizes, radius=0.71, startangle=90, counterclock=False,
        colors=mod_cols, wedgeprops=dict(width=0.24, edgecolor="white", linewidth=1.25),
    )
    ds_sizes, ds_cols = [], []
    for m in MODALITIES_ALL_10:
        ds_cnt = defaultdict(int)
        for ds, _ in mod_groups[m]:
            ds_cnt[ds] += 1
        base_rgb = np.array(matplotlib.colors.to_rgb(MOD_COLOR[m]))
        for idx_d, (_, cnt) in enumerate(ds_cnt.items()):
            ds_sizes.append(cnt)
            tint = 0.78 + 0.15 * (idx_d % 2)
            ds_cols.append(tuple(np.clip(base_rgb * tint + (1 - tint) * 0.96, 0, 1)))
    ax_sb.pie(
        ds_sizes, radius=0.89, startangle=90, counterclock=False,
        colors=ds_cols, wedgeprops=dict(width=0.17, edgecolor="white", linewidth=0.85),
    )
    tgt_ordered, tgt_cols = [], []
    for m in MODALITIES_ALL_10:
        base_rgb = np.array(matplotlib.colors.to_rgb(MOD_COLOR[m]))
        light_rgb = tuple(np.clip(base_rgb * 0.48 + 0.52, 0, 1))
        for _, tid in mod_groups[m]:
            tgt_cols.append(light_rgb)
            tgt_ordered.append((m, tid))
    wedges_out, _ = ax_sb.pie(
        [1] * len(TARGETS_43), radius=1.04, startangle=90, counterclock=False,
        colors=tgt_cols, wedgeprops=dict(width=0.14, edgecolor="white", linewidth=0.65),
    )
    short_in = {"Ultrasound": "US", "Endoscopy": "Endo", "Pathology": "Path.", "X-ray": "X-ray", "Dermoscopy": "Dermo."}
    for w, m, sz in zip(wedges_in, MODALITIES_ALL_10, mod_sizes):
        ang = 0.5 * (w.theta1 + w.theta2)
        rad = np.deg2rad(ang)
        tcol = "white" if m in ("CT", "MR", "Fundus", "Pathology", "X-ray") else "#1A1A1A"
        lbl_m = short_in.get(m, m)
        if sz >= 3:
            ax_sb.text(0.59 * np.cos(rad), 0.59 * np.sin(rad), lbl_m,
                       ha="center", va="center", fontsize=8.4, fontweight="bold", color=tcol)
        else:
            rot = ang if np.cos(rad) >= 0 else ang + 180
            ax_sb.text(0.59 * np.cos(rad), 0.59 * np.sin(rad), lbl_m,
                       ha="center", va="center", rotation=rot, rotation_mode="anchor",
                       fontsize=8.1, fontweight="bold", color=tcol)
    for w, (m, tid) in zip(wedges_out, tgt_ordered):
        ang = 0.5 * (w.theta1 + w.theta2)
        rad = np.deg2rad(ang)
        x_t, y_t = 1.085 * np.cos(rad), 1.085 * np.sin(rad)
        ha = "left" if np.cos(rad) >= 0 else "right"
        rot = ang if np.cos(rad) >= 0 else ang + 180
        ax_sb.text(x_t, y_t, SHORT_TARGET[tid], ha=ha, va="center",
                   rotation=rot, rotation_mode="anchor", fontsize=8.4, color="#111111")
    ax_sb.text(0, 0, "MedICL-Bench\n10 modalities\n19 datasets · 43 targets\n4,629 subject/view records\n6,737 pairs",
               ha="center", va="center", fontsize=8.9, fontweight="bold", color=PLUM_DARK, linespacing=1.13)
    ax_sb.set_xlim(-1.32, 1.32)
    ax_sb.set_ylim(-1.32, 1.32)

    # A-top-right: 2x5 Ten-Modality Clinical Thumbnails (NO verbose title; bold black Times New Roman n=..., gt=...)
    for idx, mo in enumerate(MODALITIES_ALL_10):
        r_i, c_i = idx // 5, idx % 5
        x_im = 0.515 + c_i * 0.095
        y_im = 0.884 - r_i * 0.108
        ax_im = fig.add_axes([x_im, y_im, 0.086, 0.074])
        draw_pic(ax_im, EX["modalities"][mo])
        for sp in ax_im.spines.values():
            sp.set_visible(True); sp.set_color("#222222"); sp.set_linewidth(0.6)
        n_pts, n_gt = MOD_COUNTS[mo]
        fig.text(x_im + 0.043, y_im + 0.078, MOD_SHORT_10[idx], ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color="#111111")
        fig.text(x_im + 0.043, y_im - 0.004, f"n={n_pts}, gt={n_gt}", ha="center", va="top",
                 fontsize=8.3, fontweight="bold", color="#111111")

    # A-bottom-right: Foreground Intensity White-Box Violins
    ax_v = fig.add_axes([0.556, 0.578, 0.432, 0.148])
    vdata = [stats_data["mod_intensities"][m] for m in MODALITIES_ALL_10]
    parts = ax_v.violinplot(vdata, positions=np.arange(10), widths=0.72,
                            showmeans=False, showmedians=False, showextrema=False)
    for idx, (pc, m) in enumerate(zip(parts["bodies"], MODALITIES_ALL_10)):
        pc.set_facecolor(MOD_COLOR[m])
        pc.set_edgecolor("#222222")
        pc.set_alpha(0.78)
        pc.set_linewidth(0.65)
        arr = np.asarray(vdata[idx])
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        ax_v.vlines(idx, np.percentile(arr, 5), np.percentile(arr, 95), color="#222222", lw=0.8, zorder=3)
        ax_v.add_patch(mpatches.Rectangle((idx - 0.11, q1), 0.22, q3 - q1,
                                          facecolor="white", edgecolor="#111111", lw=0.75, zorder=4))
        ax_v.hlines(med, idx - 0.11, idx + 0.11, color=PLUM_DARK, lw=1.4, zorder=5)
    ax_v.set_xticks(np.arange(10))
    ax_v.set_xticklabels(MOD_SHORT_10, rotation=24, ha="right", fontsize=8.8, color="#111111")
    ax_v.set_ylim(-0.02, 1.04)
    ax_v.set_yticks([0.0, 0.5, 1.0])
    ax_v.set_ylabel("Intensity (I / 255)", fontsize=9.2, color="#111111")
    ax_v.set_title("Foreground intensity distributions (62,400 values)", fontsize=9.8, pad=5, color="#111111")
    style_nature_panel(ax_v, "y")

    # ==========================================================================
    # PANEL B (Middle, y: 0.305 -> 0.525): ORIGINAL METHOD WORKFLOW (PURE TNR VECTOR)
    # ==========================================================================
    tag(fig, 0.005, 0.515, "B", 15.5)
    ax_w = fig.add_axes([0.015, 0.312, 0.975, 0.205])
    ax_w.set_xlim(0, 100)
    ax_w.set_ylim(0, 22)
    ax_w.axis("off")

    # 1. Left column: Annotated support examples + Instructions & support controls
    ax_w.text(11.8, 20.6, "Annotated support examples", ha="center", va="center",
              fontsize=9.8, fontweight="bold", color="#111111")
    ax_w.add_patch(mpatches.Rectangle((0.6, 13.0), 22.4, 6.2, facecolor="white", edgecolor="#111111", lw=1.0, zorder=2))
    ax_w.imshow(b64_img("img_1"), extent=[1.0, 22.6, 13.4, 18.8], aspect="auto", zorder=3)

    ax_w.text(11.8, 11.4, "Instructions and support controls", ha="center", va="center",
              fontsize=9.6, fontweight="bold", color="#111111")
    ax_w.add_patch(mpatches.FancyBboxPatch(
        (0.8, 6.2), 22.0, 3.6, boxstyle="round,pad=0.2,rounding_size=0.6",
        facecolor=BERRY_MID, edgecolor="#111111", lw=0.9, zorder=2
    ))
    ax_w.text(11.8, 8.0, "“Classify / locate / segment {target}”", ha="center", va="center",
              fontsize=8.9, fontweight="bold", color="white", zorder=3)
    ax_w.add_patch(mpatches.FancyBboxPatch(
        (0.8, 1.4), 22.0, 3.6, boxstyle="round,pad=0.2,rounding_size=0.6",
        facecolor=TEAL_DEEP, edgecolor="#111111", lw=0.9, zorder=2
    ))
    ax_w.text(11.8, 3.2, "“Switch A↔B · Label-Flip · Mask-Only”", ha="center", va="center",
              fontsize=8.9, fontweight="bold", color="white", zorder=3)

    # Plus sign
    ax_w.text(24.7, 10.6, "+", ha="center", va="center", fontsize=15.0, fontweight="bold", color="#111111")

    # 2. Query image (x_q) with subtle patch grid overlay + pure Times New Roman label
    ax_w.imshow(b64_img("img_0"), extent=[26.6, 40.6, 4.0, 18.6], aspect="auto", zorder=2)
    # Restore subtle white patch grid from original workflow
    for gx in np.linspace(28.2, 39.0, 7):
        ax_w.plot([gx, gx], [5.8, 15.8], color="white", alpha=0.35, lw=0.55, zorder=3)
    for gy in np.linspace(5.8, 15.8, 6):
        ax_w.plot([28.2, 39.0], [gy, gy], color="white", alpha=0.35, lw=0.55, zorder=3)
    ax_w.add_patch(mpatches.Rectangle((26.6, 4.0), 14.0, 14.6, facecolor="none", edgecolor="#111111", lw=0.9, zorder=4))
    ax_w.text(36.35, 2.0, "Query image (", ha="right", va="center", fontsize=9.8, fontweight="bold", color="#111111")
    ax_w.text(36.45, 2.0, "x", ha="left", va="center", fontsize=9.8, fontweight="bold", style="italic", color="#111111")
    ax_w.text(37.25, 1.48, "q", ha="left", va="center", fontsize=7.5, fontweight="bold", style="italic", color="#111111")
    ax_w.text(37.95, 2.0, ")", ha="left", va="center", fontsize=9.8, fontweight="bold", color="#111111")

    # Arrow to 10 Modalities column
    ax_w.annotate("", xy=(43.2, 11.3), xytext=(41.0, 11.3),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.3", color="#111111", lw=1.1))

    # 3. 10 Modalities stack + feature bars
    ax_w.text(46.2, 20.6, "10 Modalities", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#111111")
    ax_w.add_patch(mpatches.FancyBboxPatch(
        (43.5, 1.2), 5.4, 18.2, boxstyle="round,pad=0.15,rounding_size=0.5",
        facecolor="white", edgecolor="#111111", lw=0.95, zorder=2
    ))
    bar_lens = [(4.4, 1.7), (3.8, 2.1), (4.1, 1.6), (3.4, 2.2)]
    y_slots = [15.0, 10.8, 6.6, 1.8]
    for k_i, (ys, (bl1, bl2)) in enumerate(zip(y_slots, bar_lens)):
        ax_w.imshow(b64_img(f"img_{k_i + 2}"), extent=[44.1, 48.3, ys, ys + 3.4], aspect="auto", zorder=3)
        ax_w.add_patch(mpatches.Rectangle((44.1, ys), 4.2, 3.4, facecolor="none", edgecolor=BERRY_MID, lw=0.75, zorder=4))
        ax_w.add_patch(mpatches.Rectangle((49.9, ys + 1.85), bl1, 1.2, facecolor=PLUM_DARK, edgecolor="#111111", lw=0.65, zorder=3))
        ax_w.add_patch(mpatches.Rectangle((49.9, ys + 0.35), bl2, 1.1, facecolor=TEAL_DEEP, edgecolor="#111111", lw=0.65, zorder=3))
    # Vertical ellipsis dots between 3rd and 4th thumbnail
    for yd in (5.95, 5.60, 5.25):
        ax_w.plot(46.2, yd, "o", color="#111111", markersize=1.6, zorder=4)

    # Clean curly brace from x=55.0 to x=57.2
    y_br = np.linspace(1.8, 18.6, 120)
    mid_y = 10.2
    half_y = 8.4
    t_br = (y_br - mid_y) / half_y
    x_br = 55.2 + 1.15 * (1.0 - np.abs(t_br) ** 2.2) + 0.75 * np.exp(-((y_br - mid_y) / 1.1) ** 2)
    ax_w.plot(x_br, y_br, color="#111111", lw=1.05)

    # 4. 13 frozen systems (vertical list inspired by Neidlinger Panel B!)
    ax_w.text(61.5, 11.4, "13 frozen\nsystems\n(4 interfaces)", ha="center", va="center",
              fontsize=9.6, fontweight="bold", color=PLUM_DARK, linespacing=1.22)
    ax_w.annotate("", xy=(67.3, 11.4), xytext=(65.3, 11.4),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.3", color="#111111", lw=1.1))

    # 5. Four Output Modalities (Labels / Boxes / Masks / Negative slices)
    out_specs = [
        (67.8, "Labels",          "Symbol mapping\nDemonstration\nfollowing"),
        (75.8, "Boxes",           "Spatial grounding\nTarget switching"),
        (83.8, "Masks",           "Delineation\n(10 modalities)"),
        (91.8, "Negative slices", "Absent-target\nrejection"),
    ]
    for idx_o, (xo, top_lbl, bot_lbl) in enumerate(out_specs):
        ax_w.text(xo + 3.6, 17.8, top_lbl, ha="center", va="center", fontsize=9.4, fontweight="bold", color="#111111")
        if idx_o == 0:
            ax_w.add_patch(mpatches.Rectangle((xo, 7.6), 7.2, 8.6, facecolor="white", edgecolor="#111111", lw=0.95, zorder=2))
            for k_b, (bw_o, col_o) in enumerate([(5.6, PLUM_DARK), (3.0, TEAL_DEEP), (1.7, ROSE_WARM)]):
                ax_w.add_patch(mpatches.Rectangle((xo + 0.7, 13.5 - k_b * 2.55), bw_o, 1.85,
                                                  facecolor=col_o, edgecolor="#111111", lw=0.65, zorder=3))
        else:
            ax_w.imshow(b64_img(f"img_{idx_o + 5}"), extent=[xo, xo + 7.2, 7.6, 16.2], aspect="auto", zorder=2)
            ax_w.add_patch(mpatches.Rectangle((xo, 7.6), 7.2, 8.6, facecolor="none", edgecolor="#111111", lw=0.9, zorder=3))
            if idx_o == 1:  # Cyan detection box on Boxes thumbnail
                ax_w.add_patch(mpatches.Rectangle((xo + 1.55, 9.75), 3.7, 3.65, facecolor="none",
                                                  edgecolor="#00E5FF", lw=1.75, zorder=4))
            elif idx_o == 3:  # Null/abstention circle badge on Negative slices thumbnail
                ax_w.add_patch(mpatches.Ellipse((xo + 5.75, 14.55), 2.1, 2.55, facecolor=TEAL_DEEP,
                                                edgecolor="white", lw=1.1, zorder=4))
                ax_w.text(xo + 5.75, 14.55, "Ø", ha="center", va="center",
                          fontsize=9.2, fontweight="bold", color="white", zorder=5)
        ax_w.text(xo + 3.6, 6.2, bot_lbl, ha="center", va="top", fontsize=8.3,
                  fontweight="bold", color=PLUM_DARK, linespacing=1.18)

    # ==========================================================================
    # PANEL C (Bottom, y: 0.020 -> 0.285): NEIDLINGER FIG. 1C METRICS + STORYLINE
    # ==========================================================================
    tag(fig, 0.005, 0.278, "C", 15.5)

    # --- C-Left: 2x3 Minimalist Neidlinger-Style Metric Icon Boxes ---
    metric_specs = [
        (0, 0, "Follow vs. Prior", "bars_conflict"),
        (0, 1, "Switch Gain",      "bell_diff"),
        (0, 2, "Box IoU",          "box_iou"),
        (1, 0, "Mod10 Dice",       "mask_dice"),
        (1, 1, "Valid Rejection",  "three_state"),
        (1, 2, "Spearman ρ",       "scatter_rho"),
    ]
    c_x0, c_y0 = 0.032, 0.068
    box_w, box_h = 0.095, 0.082
    dx_m, dy_m = 0.109, 0.106

    for r_m, c_m, mlbl, kind in metric_specs:
        ax_m = fig.add_axes([c_x0 + c_m * dx_m, c_y0 + (1 - r_m) * dy_m, box_w, box_h])
        ax_m.set_xlim(0, 10)
        ax_m.set_ylim(0, 10)
        ax_m.set_xticks([]); ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(True); sp.set_color("#111111"); sp.set_linewidth(1.0)
        ax_m.set_facecolor("white")

        if kind == "bars_conflict":
            # Grouped mini bars in Neidlinger plum/berry/rose
            xs_m = [1.4, 2.6, 4.4, 5.6, 7.4, 8.6]
            hs_m = [8.2, 7.6, 7.4, 3.0, 7.8, 2.6]
            cs_m = [PLUM_DARK, BERRY_MID, PLUM_DARK, ROSE_WARM, PLUM_DARK, ROSE_WARM]
            for xv, hv, cv in zip(xs_m, hs_m, cs_m):
                ax_m.add_patch(mpatches.Rectangle((xv - 0.45, 0.6), 0.9, hv, facecolor=cv, edgecolor="none", alpha=0.88))
        elif kind == "bell_diff":
            # Two shifted bell curves (Requested vs Alternative overlap)
            xx = np.linspace(0.5, 9.5, 120)
            y1 = 0.8 + 7.2 * np.exp(-0.5 * ((xx - 3.6) / 1.15) ** 2)
            y2 = 0.8 + 7.8 * np.exp(-0.5 * ((xx - 6.6) / 1.15) ** 2)
            ax_m.fill_between(xx, 0.8, y1, color="#C89EB8", alpha=0.55)
            ax_m.fill_between(xx, 0.8, y2, color=BERRY_MID, alpha=0.72)
            ax_m.plot(xx, y1, color="#111111", lw=0.9)
            ax_m.plot(xx, y2, color="#111111", lw=0.95)
            ax_m.axhline(0.8, color="#111111", ls="--", lw=0.75)
        elif kind == "box_iou":
            # Overlapping reference & predicted boxes with plum intersection
            ax_m.add_patch(mpatches.Rectangle((1.6, 3.2), 4.8, 5.2, facecolor="#DFC5D4", edgecolor="#111111", lw=1.0))
            ax_m.add_patch(mpatches.Rectangle((3.6, 1.6), 4.8, 5.2, facecolor="#C89EB8", edgecolor="#111111", lw=1.0, alpha=0.82))
            ax_m.add_patch(mpatches.Rectangle((3.6, 3.2), 2.8, 3.6, facecolor=PLUM_DARK, edgecolor="#111111", lw=0.9, alpha=0.88))
        elif kind == "mask_dice":
            # Overlapping smooth ellipses (Dice intersection)
            e1 = mpatches.Ellipse((4.0, 5.2), 5.6, 6.2, angle=18, facecolor="#DFC5D4", edgecolor="#111111", lw=0.95)
            e2 = mpatches.Ellipse((6.0, 4.8), 5.6, 6.2, angle=-14, facecolor="#B96F95", edgecolor="#111111", lw=0.95, alpha=0.75)
            ax_m.add_patch(e1); ax_m.add_patch(e2)
            e_in = mpatches.Ellipse((5.0, 5.0), 3.1, 4.9, facecolor=BERRY_MID, edgecolor="none", alpha=0.88)
            ax_m.add_patch(e_in)
        elif kind == "three_state":
            # 3-state stacked horizontal bars (R / F / U) matching negative-slice decoupling
            for row_k, (r_w, f_w, u_w) in enumerate([(7.2, 1.6, 0.0), (5.8, 0.4, 2.6), (0.0, 4.2, 4.6)]):
                yy = 7.0 - row_k * 2.8
                ax_m.add_patch(mpatches.Rectangle((0.6, yy), r_w, 1.7, facecolor=PLUM_DARK, edgecolor="white", lw=0.5))
                ax_m.add_patch(mpatches.Rectangle((0.6 + r_w, yy), f_w, 1.7, facecolor=ROSE_WARM, edgecolor="white", lw=0.5))
                ax_m.add_patch(mpatches.Rectangle((0.6 + r_w + f_w, yy), u_w, 1.7, facecolor=SLATE_LIGHT, edgecolor="white", lw=0.5))
        elif kind == "scatter_rho":
            # Exact Neidlinger Pearson's r / Spearman rho scatter icon
            rng_m = np.random.default_rng(12)
            xs_s = np.linspace(1.1, 8.9, 22)
            ys_s = np.clip(0.85 * xs_s + 0.7 + rng_m.normal(0, 0.95, len(xs_s)), 1.0, 9.2)
            ax_m.plot([1.0, 9.0], [1.6, 8.6], color="#111111", ls="--", lw=0.85)
            ax_m.scatter(xs_s, ys_s, s=7.5, color="#111111", zorder=3)

        ax_m.set_xlabel(mlbl, fontsize=8.8, fontweight="bold", color="#111111", labelpad=3)

    fig.text(c_x0 + 1.5 * dx_m - 0.007, 0.018, "Evaluation Metrics", ha="center", va="center",
             fontsize=10.6, fontweight="bold", color="#111111")

    # --- C-Right: SegScale-Style Three-Row Visual Benchmark Overview (Icons Only, Zero Boxes / Vertical Lines / Gray Text) ---
    ax_f = fig.add_axes([0.392, 0.048, 0.598, 0.238])
    ax_f.set_xlim(0, 100)
    ax_f.set_ylim(0, 36)
    ax_f.axis("off")

    def mini_arrow(x1, y1, x2, y2):
        ax_f.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22",
                                      color="#111111", lw=0.95), zorder=5)

    def pil_from_ex(b64_str):
        return Image.open(io.BytesIO(base64.b64decode(b64_str)))

    LAVENDER_FILL = "#ECE2F0"
    LAVENDER_EDGE = "#4B2C5E"
    SKY_SOFT      = "#D9E8F2"

    # Horizontal thin separators only (zero vertical lines anywhere)
    ax_f.plot([0.5, 99.5], [23.8, 23.8], color="#D6D2DA", lw=0.8)
    ax_f.plot([0.5, 99.5], [11.9, 11.9], color="#D6D2DA", lw=0.8)

    # ------------------------------------------------------------------
    # ROW 1 (y: 24.4 -> 35.6): Stage 1 — Decision
    # ------------------------------------------------------------------
    ax_f.text(0.8, 34.5, "1. Rule & Target Selection", ha="left", va="center",
              fontsize=9.3, fontweight="bold", color="#111111")
    ax_f.text(99.2, 34.5, "50 conflict · 10 box & 20 mask pairs · 226 controls/sys",
              ha="right", va="center", fontsize=8.3, color="#111111")

    # 1a. Real GlaS query -> Label-Flip SWAP ICON (no box!)
    glas_im = pil_from_ex(EX["Pathology"]["images"][-1])
    ax_f.imshow(glas_im, extent=[1.0, 9.2, 25.6, 32.6], aspect="auto", zorder=2)
    ax_f.add_patch(mpatches.Rectangle((1.0, 25.6), 8.2, 7.0, fc="none", ec="#111111", lw=0.75, zorder=3))
    ax_f.text(5.1, 24.5, "GlaS", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(9.9, 29.1, 13.0, 29.1)
    # Icon: Two circular tags (A / B) with curved top & bottom swap arrows
    ax_f.add_patch(mpatches.Circle((16.0, 29.1), 1.9, fc=PLUM_DARK, ec="#111111", lw=0.7, zorder=3))
    ax_f.text(16.0, 29.1, "A", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=4)
    ax_f.add_patch(mpatches.Circle((24.2, 29.1), 1.9, fc=ROSE_WARM, ec="#111111", lw=0.7, zorder=3))
    ax_f.text(24.2, 29.1, "B", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=4)
    ax_f.annotate("", xy=(23.3, 31.3), xytext=(16.9, 31.3),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.2", color="#111111", lw=0.95,
                                  connectionstyle="arc3,rad=-0.35"), zorder=4)
    ax_f.annotate("", xy=(16.9, 26.9), xytext=(23.3, 26.9),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.2", color="#111111", lw=0.95,
                                  connectionstyle="arc3,rad=-0.35"), zorder=4)
    ax_f.text(20.1, 24.5, "Label-Flip", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    # 1b. Real Brain MR -> Target Switch DUAL-CROSSHAIR ICON (no box, no vertical divider!)
    mr_sw = EX["switch"][2]
    ax_f.imshow(pil_from_ex(mr_sw["q"]), extent=[31.6, 39.8, 25.6, 32.6], aspect="auto", zorder=2)
    ax_f.add_patch(mpatches.Rectangle((31.6, 25.6), 8.2, 7.0, fc="none", ec="#111111", lw=0.75, zorder=3))
    ax_f.add_patch(mpatches.Rectangle((35.8, 27.3), 2.3, 2.7, fc="none", ec="#5CE1E6", lw=1.1, zorder=4))
    ax_f.add_patch(mpatches.Rectangle((36.2, 27.8), 1.5, 1.5, fc="none", ec="#F284A8", lw=1.1, zorder=5))
    ax_f.text(35.7, 24.5, "Fixed MR", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(40.5, 29.1, 43.6, 29.1)
    # Icon: Dual target reticles (Whole vs Enhancing) with switch arrow
    for cx_r, col_r, r_out in [(46.8, TEAL_DEEP, 2.1), (54.8, BERRY_MID, 1.5)]:
        ax_f.add_patch(mpatches.Circle((cx_r, 29.1), r_out, fc="none", ec=col_r, lw=1.3, zorder=3))
        ax_f.add_patch(mpatches.Circle((cx_r, 29.1), r_out * 0.42, fc=col_r, ec="none", zorder=3))
        ax_f.plot([cx_r - r_out - 0.6, cx_r - r_out + 0.3], [29.1, 29.1], color=col_r, lw=1.0, zorder=3)
        ax_f.plot([cx_r + r_out - 0.3, cx_r + r_out + 0.6], [29.1, 29.1], color=col_r, lw=1.0, zorder=3)
        ax_f.plot([cx_r, cx_r], [29.1 - r_out - 0.6, 29.1 - r_out + 0.3], color=col_r, lw=1.0, zorder=3)
        ax_f.plot([cx_r, cx_r], [29.1 + r_out - 0.3, 29.1 + r_out + 0.6], color=col_r, lw=1.0, zorder=3)
    ax_f.annotate("", xy=(52.5, 29.1), xytext=(49.6, 29.1),
                  arrowprops=dict(arrowstyle="<->,head_length=0.28,head_width=0.18", color="#111111", lw=0.95), zorder=4)
    ax_f.text(50.8, 24.5, "Target Switch", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    # 1c. Paired -> Mask-only -> Prior vs. ICL BALANCE / MAGNIFIER ICON (no box!)
    ax_f.imshow(b64_img("img_7"), extent=[62.4, 69.8, 25.6, 32.6], aspect="auto", zorder=2)
    ax_f.add_patch(mpatches.Rectangle((62.4, 25.6), 7.4, 7.0, fc="none", ec="#111111", lw=0.75, zorder=3))
    ax_f.text(66.1, 24.5, "Paired", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(70.5, 29.1, 73.6, 29.1)
    ax_f.add_patch(mpatches.Rectangle((74.2, 25.6), 7.4, 7.0, fc="#141418", ec="#111111", lw=0.75, zorder=2))
    blob_x = [76.0, 77.8, 79.6, 80.0, 78.9, 77.0, 75.6]
    blob_y = [28.4, 30.8, 30.6, 28.8, 27.2, 27.0, 27.6]
    ax_f.add_patch(mpatches.Polygon(list(zip(blob_x, blob_y)), closed=True, fc="white", ec="none", zorder=3))
    ax_f.text(77.9, 24.5, "Mask-only", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(82.3, 29.1, 85.4, 29.1)
    # Icon: Diagnostic split bars + magnifying lens (Prior vs. ICL check)
    ax_f.add_patch(mpatches.Rectangle((87.2, 26.2), 2.1, 5.4, fc=PLUM_DARK, ec="#111111", lw=0.65, zorder=3))
    ax_f.add_patch(mpatches.Rectangle((90.1, 26.2), 2.1, 1.8, fc=ROSE_WARM, ec="#111111", lw=0.65, zorder=3))
    ax_f.add_patch(mpatches.Circle((94.8, 30.0), 1.9, fc=LAVENDER_FILL, ec="#111111", lw=1.1, zorder=4))
    ax_f.plot([96.1, 97.6], [28.6, 26.8], color="#111111", lw=1.6, solid_capstyle="round", zorder=4)
    ax_f.text(92.4, 24.5, "Prior vs. ICL", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    # ------------------------------------------------------------------
    # ROW 2 (y: 12.5 -> 23.2): Stage 2 — Expression
    # ------------------------------------------------------------------
    ax_f.text(0.8, 22.4, "2. Cross-Modality Delineation", ha="left", va="center",
              fontsize=9.3, fontweight="bold", color="#111111")
    ax_f.text(99.2, 22.4, "10 modalities · 43 targets · 420-mask polygon ceiling",
              ha="right", va="center", fontsize=8.3, color="#111111")

    # 2a. Real CT scan -> Polygon [0,1000] grid -> Frameless JSON Coordinates (SegScale exact style!)
    ax_f.imshow(b64_img("img_0"), extent=[1.0, 9.2, 13.7, 20.7], aspect="auto", zorder=2)
    ax_f.add_patch(mpatches.Rectangle((1.0, 13.7), 8.2, 7.0, fc="none", ec="#111111", lw=0.75, zorder=3))
    ax_f.text(5.1, 12.6, "10-Mod scan", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(9.9, 17.2, 13.0, 17.2)
    gx0, gy0, gw, gh = 13.6, 13.7, 9.4, 7.0
    ax_f.add_patch(mpatches.Rectangle((gx0, gy0), gw, gh, fc="white", ec="#111111", lw=0.75, zorder=2))
    for k_g in range(1, 4):
        ax_f.plot([gx0 + gw * k_g / 4, gx0 + gw * k_g / 4], [gy0, gy0 + gh], color="#E5E9F0", lw=0.55, zorder=2)
        ax_f.plot([gx0, gx0 + gw], [gy0 + gh * k_g / 4, gy0 + gh * k_g / 4], color="#E5E9F0", lw=0.55, zorder=2)
    poly_pts = [(15.2, 16.6), (16.4, 19.4), (19.5, 19.7), (21.5, 18.3), (20.8, 15.8), (18.2, 14.7), (15.8, 15.1)]
    ax_f.add_patch(mpatches.Polygon(poly_pts, closed=True, fc=SKY_SOFT, ec=TEAL_DEEP, lw=1.1, zorder=3))
    for px, py in poly_pts:
        ax_f.plot(px, py, "o", color=PLUM_DARK, markersize=1.8, zorder=4)
    ax_f.text(gx0 + gw / 2.0, 12.6, "Polygon [0,1000]", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(23.7, 17.2, 26.6, 17.2)
    # Frameless coordinate sequence (just like SegScale!)
    ax_f.text(33.8, 18.2, "[[[496, 281],", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PLUM_DARK)
    ax_f.text(33.8, 16.0, "[512, 304], ...]]", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PLUM_DARK)
    ax_f.text(33.8, 12.6, "JSON Coords", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    # 2b. Pixel mask -> 3x3 Dense Pixel Mosaic ICON (no box, no vertical divider!)
    ax_f.add_patch(mpatches.Rectangle((44.6, 13.7), 7.6, 7.0, fc="#141418", ec="#111111", lw=0.75, zorder=2))
    m_pts = [(45.9, 16.5), (47.1, 19.4), (49.8, 19.6), (51.1, 17.9), (50.4, 15.5), (47.6, 14.8)]
    ax_f.add_patch(mpatches.Polygon(m_pts, closed=True, fc="white", ec="none", zorder=3))
    ax_f.text(48.4, 12.6, "Pixel mask", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(52.9, 17.2, 55.8, 17.2)
    # Icon: 3x3 pixel mosaic grid
    px0, py0, ps = 57.0, 14.2, 2.0
    pix_grid = [
        [BLUSH_SOFT, BERRY_MID, BLUSH_SOFT],
        [BERRY_MID,  PLUM_DARK, BERRY_MID],
        [BLUSH_SOFT, BERRY_MID, TEAL_DEEP],
    ]
    for ri in range(3):
        for ci in range(3):
            ax_f.add_patch(mpatches.Rectangle((px0 + ci * ps, py0 + (2 - ri) * ps), ps, ps,
                                              fc=pix_grid[ri][ci], ec="white", lw=0.8, zorder=3))
    ax_f.add_patch(mpatches.Rectangle((px0, py0), 3 * ps, 3 * ps, fc="none", ec="#111111", lw=0.8, zorder=4))
    ax_f.text(px0 + 1.5 * ps, 12.6, "Gen / ICL", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    # 2c. Spatial Prompt Click ICON (dashed box + point star) -> Decoded mask (no box!)
    ax_f.add_patch(mpatches.Rectangle((71.4, 14.3), 7.4, 5.8, fc=SKY_SOFT, ec=TEAL_DEEP, ls="--", lw=1.25, zorder=2))
    # Corner handles on box
    for hx, hy in [(71.4, 14.3), (78.8, 14.3), (71.4, 20.1), (78.8, 20.1)]:
        ax_f.add_patch(mpatches.Rectangle((hx - 0.45, hy - 0.45), 0.9, 0.9, fc=TEAL_DEEP, ec="none", zorder=3))
    # Center positive click point + halo
    ax_f.add_patch(mpatches.Circle((75.1, 17.2), 1.45, fc="none", ec=BERRY_MID, lw=0.95, zorder=4))
    ax_f.add_patch(mpatches.Circle((75.1, 17.2), 0.65, fc=BERRY_MID, ec="white", lw=0.5, zorder=5))
    ax_f.text(75.1, 12.6, "Prompt + SAM2.1", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(80.6, 17.2, 85.4, 17.2)
    ax_f.imshow(b64_img("img_7"), extent=[86.4, 94.8, 13.7, 20.7], aspect="auto", zorder=2)
    ax_f.add_patch(mpatches.Rectangle((86.4, 13.7), 8.4, 7.0, fc="none", ec="#111111", lw=0.75, zorder=3))
    ax_f.text(90.6, 12.6, "Decoded mask", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    # ------------------------------------------------------------------
    # ROW 3 (y: 0.5 -> 11.4): Stage 3 — Reliability
    # ------------------------------------------------------------------
    ax_f.text(0.8, 10.5, "3. Rejection & Reliability", ha="left", va="center",
              fontsize=9.3, fontweight="bold", color="#111111")
    ax_f.text(99.2, 10.5, "32 negative slices · 5 support folds · cross-task ρ · API cost",
              ha="right", va="center", fontsize=8.3, color="#111111")

    # 3a. Negative slice -> Three Circular Status Badge ICONS (no boxes!)
    ax_f.imshow(b64_img("img_8"), extent=[1.0, 9.2, 1.9, 8.9], aspect="auto", zorder=2)
    ax_f.add_patch(mpatches.Rectangle((1.0, 1.9), 8.2, 7.0, fc="none", ec="#111111", lw=0.75, zorder=3))
    ax_f.text(5.1, 0.85, "Neg. slice", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(9.9, 5.4, 13.0, 5.4)
    badge_specs = [
        (16.0, PLUM_DARK,   "Ø", "R"),
        (22.6, ROSE_WARM,   "!", "F"),
        (29.2, SLATE_LIGHT, "×", "U"),
    ]
    for cx_b, col_b, sym_b, sub_b in badge_specs:
        ax_f.add_patch(mpatches.Circle((cx_b, 6.2), 2.15, fc=col_b, ec="#111111", lw=0.75, zorder=3))
        ax_f.text(cx_b, 6.2, sym_b, ha="center", va="center", fontsize=9.6, fontweight="bold", color="white", zorder=4)
        ax_f.text(cx_b, 3.0, sub_b, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111", zorder=4)
    ax_f.text(22.6, 0.85, "R · F · U (1s → 3s)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    # 3b. Five-fold support resampling stacked cards (no vertical divider!)
    for fk in range(4, -1, -1):
        ox = 38.6 + fk * 1.15
        oy = 2.1 + fk * 0.45
        ax_f.add_patch(mpatches.Rectangle((ox, oy), 8.2, 4.9, fc=LAVENDER_FILL if fk == 0 else "white",
                                          ec="#111111", lw=0.75, zorder=2 + (4 - fk)))
    ax_f.text(42.7, 4.55, "5 Folds", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#111111", zorder=8)
    ax_f.text(45.0, 0.85, "Support ±SD", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(52.6, 5.4, 55.8, 5.4)

    # 3c. Mini lower-triangular Spearman agreement matrix
    mx0, my0, msz = 56.8, 2.0, 1.72
    mini_vals = [
        [0.82],
        [0.65, 0.73],
        [0.40, 0.64, 0.58],
        [0.14, 0.19, 0.62, 0.28],
    ]
    for ri, row_v in enumerate(mini_vals):
        for ci, val in enumerate(row_v):
            ax_f.add_patch(mpatches.Rectangle(
                (mx0 + ci * msz, my0 + (3 - ri) * msz), msz, msz,
                fc=NEIDLINGER_PLUM_CMAP(val), ec="white", lw=0.6, zorder=3
            ))
    ax_f.text(mx0 + 2.0 * msz, 0.85, "Cross-task ρ", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    mini_arrow(65.0, 5.4, 68.4, 5.4)

    # 3d. Mini Pareto frontier scatter (zero vertical interior line!)
    fx0, fy0, fw, fh = 69.2, 2.0, 29.2, 6.8
    ax_f.add_patch(mpatches.Rectangle((fx0, fy0), fw, fh, fc=PANEL_BG, ec="#111111", lw=0.75, zorder=2))
    ax_f.plot([fx0, fx0 + fw], [fy0 + fh * 0.52, fy0 + fh * 0.52], color="white", lw=0.9, zorder=2)
    pts_p = [
        (fx0 + fw * 0.84, fy0 + fh * 0.82, PLUM_DARK,   34),
        (fx0 + fw * 0.72, fy0 + fh * 0.16, TEAL_DEEP,   24),
        (fx0 + fw * 0.48, fy0 + fh * 0.36, BERRY_MID,   30),
        (fx0 + fw * 0.19, fy0 + fh * 0.68, MAUVE_GREY,  22),
    ]
    for px, py, pc, ps in pts_p:
        ax_f.scatter([px], [py], s=ps, color=pc, edgecolor="white", lw=0.6, zorder=4)
    ax_f.text(fx0 + fw * 0.84, fy0 + fh * 0.54, "Frontier", ha="center", va="center", fontsize=7.4, fontweight="bold", color=PLUM_DARK, zorder=5)
    ax_f.text(fx0 + fw * 0.72, fy0 + fh * 0.36, "ICL", ha="center", va="center", fontsize=7.4, fontweight="bold", color=TEAL_DEEP, zorder=5)
    ax_f.text(fx0 + fw * 0.48, fy0 + fh * 0.64, "Gen", ha="center", va="center", fontsize=7.4, fontweight="bold", color=BERRY_MID, zorder=5)
    ax_f.text(fx0 + fw * 0.19, fy0 + fh * 0.40, "Open", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#111111", zorder=5)
    ax_f.text(fx0 + fw / 2.0, 0.85, "Dice vs. rejection & API cost", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    fig.text(0.692, 0.018, "Benchmark Overview", ha="center", va="center",
             fontsize=10.6, fontweight="bold", color="#111111")

    save_fig(fig, "fig1_overview")


# Figure 3. Paired target switching.
def fig3_paired_cases():
    fig = plt.figure(figsize=(12.0, 11.4))

    # --- Panel A: Same Brain MR Box Switching (Whole vs Enhancing Tumor) ---
    tag(fig, 0.005, 0.978, "A")
    ptitle(fig, 0.545, 0.985, "Box target switching on the same brain MR query (1-shot)", 11.0)
    shown_b = [V[0], V[1], V[3], V[4]]
    labs_a = ["Example", "Reference", "Gemini 4 Neon", "GPT-6.3 Astra", "Qwen3-VL-32B", "Qwen3-VL-8B"]
    for j, lbl in enumerate(labs_a):
        ptitle(fig, 0.175 + j * 0.144, 0.952, lbl, 9.6)
    for i, r in enumerate(EX["switch"][2:4]):
        y = 0.835 - i * 0.112
        fig.text(0.095, y + 0.052, ["Brain MR\nWhole tumor", "Brain MR\nEnhancing"][i],
                 ha="right", va="center", fontsize=9.8, fontweight="bold")
        for j in range(6):
            ax_i = fig.add_axes([0.108 + j * 0.144, y, 0.135, 0.105])
            if j == 0:
                draw_pic(ax_i, r["s"], r["sbox"], "support")
            elif j == 1:
                draw_pic(ax_i, r["q"], r["qbox"], "ref")
            else:
                u = r["pred"][shown_b[j - 2]]
                sc = f"{u['iou']:.1f}%" if u["status"] == "ok" else ("Empty" if u["status"] == "empty_boxes" else "Invalid")
                sub = (f"{u['gain']:+.1f} pp", "#FFB8C8" if u["gain"] < 0 else "#C8F5E8") if u["status"] == "ok" else None
                draw_pic(ax_i, r["q"], u["box"], "pred", sc, sub)

    # --- Panel B: Cross-Modality Box Switching (CT Liver/Spleen & Fundus Disc/Cup) ---
    tag(fig, 0.005, 0.692, "B")
    ptitle(fig, 0.545, 0.698, "Cross-modality paired box switching on CT and fundus photography (1-shot)", 11.0)
    row_names_b = ["CT liver", "CT spleen", "Optic disc", "Optic cup"]
    for i, c in enumerate([*EX["switch"][:2], *EX["switch"][4:]]):
        y = 0.592 - i * 0.075
        fig.text(0.095, y + 0.035, row_names_b[i], ha="right", va="center", fontsize=9.8, fontweight="bold")
        for j in range(6):
            ax_i = fig.add_axes([0.108 + j * 0.144, y, 0.135, 0.070])
            if j == 0:
                draw_pic(ax_i, c["s"], c["sbox"], "support")
            elif j == 1:
                draw_pic(ax_i, c["q"], c["qbox"], "ref")
            else:
                u = c["pred"][shown_b[j - 2]]
                sc = f"{u['iou']:.1f}%" if u["status"] == "ok" else ("Empty" if u["status"] == "empty_boxes" else "Invalid")
                draw_pic(ax_i, c["q"], u["box"], "pred", sc)

    # --- Panel C: Mask Switching 1-Shot vs 3-Shot Drift on Brain MR ---
    tag(fig, 0.005, 0.335, "C")
    ptitle(fig, 0.545, 0.342, "Mask target switching at 1 vs. 3 shots: Nano Banana 3 drift versus Gemini 4 stability", 11.0)
    heads_c = ["Example (1s)", "Reference", "NanoBan3 (1s)", "NanoBan3 (3s)", "Gemini 4 (1s)", "Gemini 4 (3s)"]
    for j, lbl in enumerate(heads_c):
        ptitle(fig, 0.175 + j * 0.144, 0.312, lbl, 9.6)
    for i, z in enumerate(P["case"]):
        y = 0.168 - i * 0.146
        fig.text(0.095, y + 0.068, ["Whole\ntumor", "Enhancing\ntumor"][i],
                 ha="right", va="center", fontsize=9.8, fontweight="bold")
        for j in range(6):
            ax_i = fig.add_axes([0.108 + j * 0.144, y, 0.135, 0.138])
            if j < 2:
                draw_pic(ax_i, z["support" if j == 0 else "query"])
            else:
                item = z["masks"][NANO if j < 4 else V[0]][j % 2]
                sub = (f"{item['gain']:+.2f} pp", "#FFB8C8" if item["gain"] < 0 else "white")
                draw_pic(ax_i, item["overlay"], score=f"{item['dice']:.1f}%", subscore=sub)

    save_fig(fig, "fig3_paired_cases")


# Figure 6. Ten-modality gallery.
def fig6_qualitative_gallery():
    z = read_json("gallery.json")
    fig = plt.figure(figsize=(12.0, 12.8))
    labs = ["Support", "Query", "Qwen-8B", "Qwen+SAM", "Gemini 4", "GPT-6.3", "NanoBan3", "GPT-Img2.6", "SegGPT", "UniverSeg"]
    order_c = [0, 1, 8, 9, 3, 2, 4, 5, 6, 7]
    units = ["Lung fields", "Cardiac US", "Melanoma", "Polyp", "Optic disc", "MR liver",
             "OCT fluid", "CT liver", "PET liver", "Glands", "Nuclei", "Nuclei ×3"]
    row_seq = [6, 1, 3, 2, 0, 4, 5, 7, 8, 9, 10, 11]

    for i, ii in enumerate(row_seq):
        y = 0.892 - i * 0.079
        fig.text(0.098, y + 0.036, units[ii], ha="right", va="center", fontsize=10.4, fontweight="bold", color=INK)
        for j, a in enumerate(order_c):
            x = 0.106 + j * 0.0885
            if i == 0:
                ptitle(fig, x + 0.042, 0.980, labs[j], 9.4)
            ax_i = fig.add_axes([x, y, 0.084, 0.074])
            item = z[ii][a]
            draw_pic(ax_i, item["im"])
            for bx, by, bw, bh in item["boxes"]:
                ax_i.add_patch(mpatches.Rectangle(
                    (bx, 1 - by - bh), bw, bh, transform=ax_i.transAxes, fill=False,
                    edgecolor="#00E5FF" if (ii != 10 or bw > 0.45) else "#FFD330", linestyle="--", lw=0.85
                ))
            if ii == 10 and a < 2:
                ax_i.add_patch(mpatches.Rectangle(
                    (1 / 3, 1 / 3), 1 / 3, 1 / 3, transform=ax_i.transAxes, fill=False,
                    edgecolor="#FFE330", linestyle="--", lw=0.95
                ))
            if ii < 11 and a > 1:
                mk = [None, None, V[1], V[0], NANO, "gpt-image-2.6-sunburst",
                      "seggpt", "universeg", V[4], "qwen3-vl-8b-sam2.1"][a]
                ax_i.text(0.98, 0.97, f"{X[mk]['illustrated'][ii]:.1f}%", color="white",
                          transform=ax_i.transAxes, ha="right", va="top", fontsize=8.8, fontweight="bold",
                          bbox=dict(facecolor="#1B1420", alpha=0.72, pad=0.7, edgecolor="none"))

    save_fig(fig, "fig6_qualitative_gallery")


ALL_FUNCS = [("1", fig1_atlas), ("3", fig3_paired_cases), ("6", fig6_qualitative_gallery)]
if __name__ == "__main__":
    for key, fn in ALL_FUNCS:
        if len(sys.argv)==1 or key in sys.argv[1:]:
            fn()
            print("Generated figure",key)
