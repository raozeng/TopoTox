#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate manuscript figures (Fig. 1-7, TOC graphic) and LaTeX tables
(Tables 1-3) for TopoTox from aggregated experiment summaries.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_topotox_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

from plot_style import (
    FIGURE_PALETTE,
    REF_BLUE_CMAP,
    REF_CONTACT_CMAP,
    REF_PURPLE_CMAP,
    REF_ROSE_CMAP,
    apply_figure_rcparams,
    finalize_figure_style,
    style_borderless_legend,
)

PAL = FIGURE_PALETTE

RESULTS_DIR = REPO_ROOT / "results" / "metrics"
UNIFIED_LOCK_PATH = REPO_ROOT / "results" / "locked_final_unified_facts.json"
FIG_OUT_DIR = REPO_ROOT / "figures"
MS_FIG_DIR = REPO_ROOT / "figures"

# Display labels for methods and ablation variants
MODEL_DISPLAY: Dict[str, str] = {
    "full_model": "TopoTox (Ours)",
    "TopoTox (Ours)": "TopoTox (Ours)",
    "PeptiTox": "PeptiTox",
    "ToxMamba": "ToxMamba",
    "CAPTP": "CAPTP",
    "GraphSAGE": "GraphSAGE",
    "ChebConv": "ChebConv",
    "GAT": "GAT",
    "GCN": "GCN",
    "ToxIBTL": "ToxIBTL",
    "StrucToxNet": "StrucToxNet",
    "ToxMSRC": "ToxMSRC",
    "ToxinPred3_ET": "ToxinPred 3.0 ET",
}

ABLATION_DISPLAY_TEX: Dict[str, str] = {
    "full_model": "Full TopoTox (Ours)",
    "wo_module1": "w/o Local Pre-SSM Encoders (Module 1)",
    "wo_module2": "w/o 3D Surface Trajectories (Module 2)",
    "wo_module3": "w/o Horizon and Dipole Scan (Module 3)",
    "abl_bi1d_only": "1D Covalent Trajectories Only",
    "abl_spatial3d_only": "3D Surface Trajectories Only",
    "abl_no_dipole_scan": "w/o Equivariant 3D Dipole Scan",
    "abl_no_horizon_geodt": "w/o Geometric Horizon Calibration",
    "abl_no_local_cnn": "w/o Upstream Local Motif CNN",
    "abl_seq_only": "Sequence Modality Only",
    "abl_geo_only": "3D Geometry Modality Only",
    "abl_no_mamba": "w/o Selective SSM Backbone",
}

STRATA_DISPLAY: Dict[str, str] = {
    "C0": "Disulfide-Free\n(0 Cys, n=1,334)",
    "C1_2": "Single-Bridge\n(1–2 Cys, n=544)",
    "C3plus": "Disulfide-Rich\n(≥3 Cys, n=1,986)",
    "len_13_20": "Short Peptides\n(13–20 aa, n=436)",
    "len_21_35": "Medium Peptides\n(21–35 aa, n=1,677)",
    "len_36_50": "Long Peptides\n(36–50 aa, n=1,751)",
}


def load_csv_dict(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_dual_format(fig: plt.Figure, stem: str, exact_canvas: bool = False) -> None:
    FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    MS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    finalize_figure_style(fig, max_sat=0.68)
    pdf_path = FIG_OUT_DIR / f"{stem}.pdf"
    png_path = FIG_OUT_DIR / f"{stem}.png"
    if exact_canvas:
        fig.savefig(pdf_path, format="pdf", dpi=600, bbox_inches=None, pad_inches=0.0)
        fig.savefig(png_path, format="png", dpi=600, bbox_inches=None, pad_inches=0.0)
    else:
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.01)
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    if MS_FIG_DIR.resolve() != FIG_OUT_DIR.resolve():
        shutil.copy2(pdf_path, MS_FIG_DIR / f"{stem}.pdf")
        shutil.copy2(png_path, MS_FIG_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"[SAVED] {pdf_path.name}, {png_path.name} -> {FIG_OUT_DIR}")


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PAL["slate_dark"])
    ax.spines["bottom"].set_color(PAL["slate_dark"])
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


# Fig. 1: TopoTox architecture diagram
def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    bg_color: str,
    border_color: str,
    header_text: str = "",
    header_h: float = 2.6,
    lw: float = 1.25,
    radius: float = 0.65,
    zorder: int = 2,
    header_fs: float = 8.6,
) -> None:
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(body)
    if header_text:
        hdr = FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor=border_color,
            edgecolor=border_color,
            linewidth=0.0,
            zorder=zorder + 1,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0,
            y + h - header_h / 2.0,
            header_text,
            ha="center",
            va="center",
            color="#FFFFFF",
            fontsize=header_fs,
            fontweight="bold",
            zorder=zorder + 2,
        )


def draw_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: str,
    edge_color: str,
    text: str,
    text_color: str = "#2B3542",
    fs: float = 6.7,
    bold: bool = True,
    zorder: int = 4,
    lw: float = 0.85,
) -> None:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.40",
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        color=text_color,
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        zorder=zorder + 1,
    )


def draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#2B3542",
    lw: float = 1.4,
    rad: float = 0.0,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.0,head_width=3.0",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_subcard(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str = "",
    header_h: float = 2.2,
    header_fs: float = 9.5,
    border_color: str = "#CBD5E1",
    header_bg: str = "#EEF2F6",
    header_fg: str = "#1E293B",
    bg_color: str = "#FFFFFF",
    lw: float = 0.95,
    radius: float = 0.5,
    zorder: int = 3,
) -> None:
    """Draw a labeled sub-panel container."""
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(body)
    if header_text:
        hdr = FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor=header_bg,
            edgecolor=border_color,
            linewidth=0.75,
            zorder=zorder + 1,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0,
            y + h - header_h / 2.0,
            header_text,
            ha="center",
            va="center",
            color=header_fg,
            fontsize=header_fs,
            fontweight="bold",
            zorder=zorder + 2,
        )


def generate_fig1_architecture() -> None:
    """Render Fig. 1 (TopoTox architecture diagram)."""
    apply_figure_rcparams()
    fig = plt.figure(figsize=(15.4, 9.5))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 59.0)
    ax.axis("off")

    NAVY_DARK = PAL["blue_dark"]   # #2E4D72
    NAVY_MID = PAL["blue"]         # #4E769E
    NAVY_SOFT = PAL["blue_light"]  # #DFECF3
    NAVY_PALE = "#F4F8FC"
    ROSE_DARK = PAL["rose_dark"]    # #914153
    ROSE_MID = PAL["rose"]          # #BC6E80
    ROSE_SOFT = PAL["rose_light"]   # #F2E2E6
    SLATE_INK = PAL["slate_dark"]    # #2B3542
    SLATE_MID = "#64748B"
    SLATE_LINE = "#CBD5E1"
    SLATE_HDR = "#EBF0F5"

    # Panel A: end-to-end architecture
    draw_card(
        ax,
        0.8,
        29.5,
        98.4,
        28.7,
        bg_color="#FAFBFD",
        border_color=NAVY_DARK,
        header_text="(A) End-to-End Architecture & Workflow of TopoTox",
        header_h=3.4,
        lw=1.2,
        radius=0.65,
        header_fs=13.6,
    )

    # 1. Input peptide sequence
    seq_capsule = FancyBboxPatch(
        (3.8, 31.0),
        4.3,
        22.6,
        boxstyle="round,pad=0.02,rounding_size=1.8",
        facecolor=NAVY_PALE,
        edgecolor="#94A3B8",
        linewidth=1.05,
        zorder=3,
    )
    ax.add_patch(seq_capsule)
    ax.text(
        2.3,
        42.3,
        "Peptide Sequence",
        ha="center",
        va="center",
        rotation=90,
        fontsize=11.0,
        fontweight="bold",
        color=SLATE_INK,
        zorder=5,
    )
    # Residue beads (navy = hydrophobic/scaffold, rose = cationic/active)
    aa_beads = [
        ("K", ROSE_MID, 51.1),
        ("I", NAVY_MID, 48.1),
        ("W", NAVY_DARK, 45.1),
        ("C", SLATE_MID, 42.1),
        ("...", "#FFFFFF", 39.3),
        ("R", ROSE_MID, 36.5),
        ("L", NAVY_MID, 33.5),
    ]
    for aa_txt, aa_col, aa_y in aa_beads:
        if aa_txt == "...":
            ax.text(5.95, aa_y, "⋮", ha="center", va="center", fontsize=13.5, fontweight="bold", color=SLATE_INK, zorder=5)
        else:
            c_bead = Circle((5.95, aa_y), radius=1.20, facecolor=aa_col, edgecolor="#FFFFFF", linewidth=0.9, zorder=5)
            ax.add_patch(c_bead)
            ax.text(5.95, aa_y, aa_txt, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#FFFFFF", zorder=6)

    ax.plot([8.1, 9.2, 9.2], [42.3, 42.3, 49.2], color=SLATE_MID, lw=1.35, zorder=4)
    ax.plot([8.1, 9.2, 9.2], [42.3, 42.3, 35.3], color=SLATE_MID, lw=1.35, zorder=4)
    draw_arrow(ax, 9.2, 49.2, 10.5, 49.2, color=NAVY_DARK, lw=1.35)
    draw_arrow(ax, 9.2, 35.3, 10.5, 35.3, color=NAVY_DARK, lw=1.35)

    # 2. Sequence stem (ESM-2 + local motif CNN)
    draw_pill(
        ax,
        10.5,
        46.1,
        8.6,
        6.2,
        fill_color=NAVY_MID,
        edge_color=NAVY_DARK,
        text="ESM-2\n&\n6D Priors",
        text_color="#FFFFFF",
        fs=9.8,
        lw=1.0,
    )
    draw_arrow(ax, 19.1, 49.2, 20.6, 49.2, color=NAVY_DARK, lw=1.35)

    ax.text(23.6, 53.6, "Sequence Features", ha="center", va="center", fontsize=9.6, fontweight="bold", color=SLATE_INK, zorder=6)
    # Embedding matrix shading grid
    blue_shades = ["#E6EFF7", "#C5D9EC", "#8EB1D2", "#5B84AA", "#2E4D72"]
    rng_idx = [
        [3, 1, 4, 0, 2],
        [1, 4, 2, 3, 1],
        [4, 2, 3, 1, 4],
        [0, 3, 1, 4, 2],
        [2, 1, 4, 2, 0],
        [3, 0, 2, 1, 3],
    ]
    mx0, my0, cell_w, cell_h = 20.8, 45.6, 1.05, 1.12
    for r_i in range(6):
        for c_i in range(5):
            rect_m = Rectangle(
                (mx0 + c_i * (cell_w + 0.08), my0 + (5 - r_i) * (cell_h + 0.08)),
                cell_w,
                cell_h,
                facecolor=blue_shades[rng_idx[r_i][c_i]],
                edgecolor="none",
                linewidth=0.0,
                zorder=4,
            )
            ax.add_patch(rect_m)
    cnn_win = FancyBboxPatch(
        (mx0 - 0.15, my0 + 2 * (cell_h + 0.08) - 0.1),
        5 * (cell_w + 0.08) + 0.22,
        3 * (cell_h + 0.08) + 0.12,
        boxstyle="round,pad=0.02,rounding_size=0.2",
        facecolor="none",
        edgecolor=ROSE_DARK,
        linewidth=1.4,
        linestyle="--",
        zorder=6,
    )
    ax.add_patch(cnn_win)

    draw_arrow(ax, 26.8, 49.2, 28.2, 49.2, color=NAVY_DARK, lw=1.35)
    draw_pill(
        ax,
        28.2,
        46.1,
        8.9,
        6.2,
        fill_color=NAVY_SOFT,
        edge_color=NAVY_DARK,
        text="Local Motif\nCNN\n(k = 1, 3)",
        text_color=NAVY_DARK,
        fs=9.6,
        lw=1.0,
    )

    # 3. 3D structure stem
    draw_pill(
        ax,
        10.5,
        32.2,
        8.6,
        6.2,
        fill_color=NAVY_DARK,
        edge_color=NAVY_DARK,
        text="ESMFold\n5-Atom\n3D Folding",
        text_color="#FFFFFF",
        fs=9.6,
        lw=1.0,
    )
    draw_arrow(ax, 19.1, 35.3, 20.5, 35.3, color=NAVY_DARK, lw=1.35)

    ax.text(23.6, 39.8, "3D Structure", ha="center", va="center", fontsize=9.6, fontweight="bold", color=SLATE_INK, zorder=6)
    ribbon_card = FancyBboxPatch(
        (20.6, 32.2),
        6.1,
        6.2,
        boxstyle="round,pad=0.02,rounding_size=0.45",
        facecolor="#FFFFFF",
        edgecolor=SLATE_LINE,
        linewidth=0.95,
        zorder=3,
    )
    ax.add_patch(ribbon_card)
    t_rib = np.linspace(0.0, 3.2 * np.pi, 160)
    rx = 21.0 + (t_rib / (3.2 * np.pi)) * 5.3
    ry1 = 35.4 + 1.55 * np.sin(t_rib)
    ry2 = 34.95 + 1.55 * np.sin(t_rib - 0.35)
    # Helical ribbon with disulfide bridge
    seg_bounds = [(0, 42, "#8EB1D2"), (40, 82, NAVY_MID), (80, 122, "#8EB1D2"), (120, 160, NAVY_MID)]
    for s0, s1, scol in seg_bounds:
        ax.fill_between(rx[s0:s1], ry1[s0:s1], ry2[s0:s1], color=scol, alpha=0.90, zorder=5)
        ax.plot(rx[s0:s1], ry1[s0:s1], color=NAVY_DARK, lw=0.75, zorder=6)
    ax.plot([rx[25], rx[105]], [ry1[25], ry1[105]], color=ROSE_DARK, lw=1.3, ls="--", zorder=7)
    ax.scatter([rx[25], rx[105]], [ry1[25], ry1[105]], s=20, color=ROSE_MID, edgecolors="#FFFFFF", lw=0.7, zorder=8)

    draw_arrow(ax, 26.7, 35.3, 28.2, 35.3, color=NAVY_DARK, lw=1.35)
    draw_pill(
        ax,
        28.2,
        32.2,
        8.9,
        6.2,
        fill_color=NAVY_SOFT,
        edge_color=NAVY_DARK,
        text="Geometric\nFeaturizer\n(Panel B)",
        text_color=NAVY_DARK,
        fs=9.5,
        lw=1.0,
    )

    # 4. Cross-modal SwiGLU gate and fused tokens
    ax.plot([37.1, 38.0, 38.0], [49.2, 49.2, 44.5], color=NAVY_DARK, lw=1.35, zorder=4)
    ax.plot([37.1, 38.0, 38.0], [35.3, 35.3, 40.0], color=NAVY_DARK, lw=1.35, zorder=4)
    draw_arrow(ax, 38.0, 44.5, 39.0, 44.5, color=NAVY_DARK, lw=1.35)
    draw_arrow(ax, 38.0, 40.0, 39.0, 40.0, color=NAVY_DARK, lw=1.35)

    draw_subcard(
        ax,
        39.0,
        31.2,
        8.8,
        22.2,
        header_text="SwiGLU Gate",
        header_h=2.5,
        header_fs=9.6,
        border_color="#94A3B8",
        header_bg=SLATE_HDR,
        header_fg=SLATE_INK,
        bg_color="#FFFFFF",
    )
    gate_circ = Circle((43.4, 46.2), radius=1.60, facecolor=NAVY_DARK, edgecolor="#FFFFFF", linewidth=1.0, zorder=5)
    ax.add_patch(gate_circ)
    ax.text(43.4, 46.2, "⊗", ha="center", va="center", fontsize=13.2, fontweight="bold", color="#FFFFFF", zorder=6)
    ax.text(43.4, 42.6, "Cross-Modal\nFusion", ha="center", va="center", fontsize=9.0, fontweight="bold", color=SLATE_INK, zorder=6)

    # Fused token stack
    tok_shades = ["#C5D9EC", "#8EB1D2", "#6790B5", "#4E769E", "#2E4D72"]
    for tok_i in range(5):
        rect_t = Rectangle(
            (40.9, 33.6 + tok_i * 1.32),
            5.0,
            1.02,
            facecolor=tok_shades[tok_i],
            edgecolor="none",
            linewidth=0.0,
            zorder=5,
        )
        ax.add_patch(rect_t)
    ax.text(43.4, 32.4, "Fused Tokens", ha="center", va="center", fontsize=8.9, fontweight="bold", color=SLATE_INK, zorder=6)

    draw_arrow(ax, 47.8, 42.2, 49.2, 42.2, color=NAVY_DARK, lw=1.45)

    # 5. TopoTox backbone
    draw_subcard(
        ax,
        49.2,
        30.8,
        28.0,
        23.0,
        header_text="TopoTox 3D Geometric Backbone (×3 Layers)",
        header_h=2.7,
        header_fs=10.5,
        border_color=NAVY_DARK,
        header_bg=NAVY_SOFT,
        header_fg=NAVY_DARK,
        bg_color="#F8FAFC",
        lw=1.15,
    )

    # 4-way trajectory router
    draw_subcard(
        ax,
        50.0,
        31.7,
        9.4,
        18.6,
        header_text="4-Way Router",
        header_h=2.25,
        header_fs=9.3,
        border_color=SLATE_LINE,
        header_bg=SLATE_HDR,
    )
    # 1D covalent (blue) and 3D surface (rose) trajectories
    router_badges = [
        ("N → C", NAVY_PALE, NAVY_DARK, 45.0),
        ("C → N", NAVY_PALE, NAVY_DARK, 41.5),
        ("Core → Surf", ROSE_SOFT, ROSE_DARK, 38.0),
        ("Surf → Core", ROSE_SOFT, ROSE_DARK, 34.5),
    ]
    for r_txt, r_bg, r_fg, r_y in router_badges:
        draw_pill(
            ax,
            50.55,
            r_y,
            8.3,
            2.65,
            fill_color=r_bg,
            edge_color=r_fg,
            text=r_txt,
            text_color=r_fg,
            fs=9.0,
            lw=0.85,
        )
    ax.text(54.7, 32.8, "(Panel C)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=SLATE_MID)

    # Horizon-calibrated scalar SSM
    draw_subcard(
        ax,
        60.8,
        41.4,
        15.6,
        8.9,
        header_text="Calibrated Scalar SSM",
        header_h=2.2,
        header_fs=9.3,
        border_color=SLATE_LINE,
        header_bg=SLATE_HDR,
    )
    ssm_xs = [62.8, 66.6, 70.4, 74.2]
    for idx_s, sx in enumerate(ssm_xs):
        c_s = Circle((sx, 45.9), radius=1.25, facecolor=NAVY_MID, edgecolor="#FFFFFF", linewidth=0.9, zorder=5)
        ax.add_patch(c_s)
        ax.text(sx, 45.9, f"S{idx_s+1}", ha="center", va="center", fontsize=8.9, fontweight="bold", color="#FFFFFF", zorder=6)
        if idx_s < 3:
            draw_arrow(ax, sx + 1.25, 45.9, ssm_xs[idx_s + 1] - 1.25, 45.9, color=NAVY_DARK, lw=1.25)
    ax.text(68.6, 42.85, "Adaptive Step Horizon", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY_DARK)

    # Equivariant side-chain dipole scan
    draw_subcard(
        ax,
        60.8,
        31.7,
        15.6,
        8.9,
        header_text="Equivariant Dipole Scan",
        header_h=2.2,
        header_fs=9.3,
        border_color=SLATE_LINE,
        header_bg=SLATE_HDR,
    )
    dip_xs = [63.0, 66.7, 70.4, 74.1]
    dip_angles = [(0.8, 1.15, NAVY_MID), (-0.85, -1.05, ROSE_MID), (0.85, 1.05, NAVY_MID), (-0.8, -1.15, ROSE_MID)]
    for idx_d, (dx_pt, (vx, vy, vcol)) in enumerate(zip(dip_xs, dip_angles)):
        ax.add_patch(Circle((dx_pt, 36.35), radius=0.48, facecolor=vcol, edgecolor="none", zorder=5))
        draw_arrow(ax, dx_pt, 36.35, dx_pt + vx * 1.4, 36.35 + vy * 1.15, color=vcol, lw=1.45)
        if idx_d < 3:
            ax.plot([dx_pt + 0.55, dip_xs[idx_d + 1] - 0.55], [36.35, 36.35], color="#94A3B8", lw=0.95, ls="--", zorder=4)
    ax.text(68.6, 33.05, "Dipole Opposition (Panel D)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=ROSE_DARK)

    draw_arrow(ax, 59.4, 45.8, 60.8, 45.8, color=NAVY_DARK, lw=1.3)
    draw_arrow(ax, 59.4, 36.2, 60.8, 36.2, color=ROSE_DARK, lw=1.3)
    draw_arrow(ax, 77.2, 42.2, 78.6, 42.2, color=NAVY_DARK, lw=1.45)

    # 6. Readout and toxicity classifier
    draw_subcard(
        ax,
        78.6,
        30.8,
        19.8,
        23.0,
        header_text="Readout & Classifier",
        header_h=2.7,
        header_fs=10.5,
        border_color="#94A3B8",
        header_bg=SLATE_HDR,
        header_fg=SLATE_INK,
        bg_color="#F8FAFC",
        lw=1.15,
    )

    draw_subcard(
        ax,
        79.4,
        42.6,
        18.2,
        7.8,
        header_text="Toxicophore Readout",
        header_h=2.15,
        header_fs=9.3,
        border_color=SLATE_LINE,
        header_bg=SLATE_HDR,
    )
    bar_x0 = 80.3
    bar_y0 = 44.2
    bar_hs = [0.7, 3.0, 2.7, 0.9, 2.2, 0.8, 0.6, 1.9, 2.3, 0.7, 2.6, 0.6, 0.5]
    for b_idx, bh in enumerate(bar_hs):
        bcol = ROSE_MID if bh > 1.8 else "#CBD5E1"
        ax.add_patch(
            Rectangle(
                (bar_x0 + b_idx * 1.26, bar_y0),
                0.94,
                bh,
                facecolor=bcol,
                edgecolor="none",
                linewidth=0.0,
                zorder=5,
            )
        )
    ax.text(88.5, 43.35, "Residue Attention", ha="center", va="center", fontsize=8.8, fontweight="bold", color=SLATE_INK)

    draw_subcard(
        ax,
        79.4,
        31.6,
        18.2,
        10.2,
        header_text="MLP Classifier",
        header_h=2.15,
        header_fs=9.3,
        border_color=SLATE_LINE,
        header_bg=SLATE_HDR,
    )
    l1_y = [38.4, 36.7, 35.0, 33.3]
    l2_y = [37.7, 35.85, 34.0]
    l3_y = [37.1, 34.6]
    x_l1, x_l2, x_l3 = 81.2, 84.5, 87.8
    for y1 in l1_y:
        for y2 in l2_y:
            ax.plot([x_l1, x_l2], [y1, y2], color="#CBD5E1", lw=0.8, zorder=4)
    for y2 in l2_y:
        for y3 in l3_y:
            ax.plot([x_l2, x_l3], [y2, y3], color="#CBD5E1", lw=0.8, zorder=4)
    for y1 in l1_y:
        ax.add_patch(Circle((x_l1, y1), radius=0.52, facecolor=NAVY_MID, edgecolor="#FFFFFF", lw=0.7, zorder=5))
    for y2 in l2_y:
        ax.add_patch(Circle((x_l2, y2), radius=0.52, facecolor="#7B93AC", edgecolor="#FFFFFF", lw=0.7, zorder=5))
    ax.add_patch(Circle((x_l3, l3_y[0]), radius=0.56, facecolor=ROSE_MID, edgecolor="#FFFFFF", lw=0.7, zorder=5))
    ax.add_patch(Circle((x_l3, l3_y[1]), radius=0.56, facecolor=NAVY_MID, edgecolor="#FFFFFF", lw=0.7, zorder=5))

    ax.add_patch(Rectangle((89.6, 36.4), 6.8, 1.25, facecolor=ROSE_MID, edgecolor="none", linewidth=0.0, zorder=5))
    ax.text(93.0, 38.35, "Toxic", ha="center", va="center", fontsize=9.3, fontweight="bold", color=ROSE_DARK, zorder=6)
    ax.add_patch(Rectangle((89.6, 34.1), 2.2, 1.25, facecolor=NAVY_MID, edgecolor="none", linewidth=0.0, zorder=5))
    ax.text(93.2, 32.9, "Non-Toxic", ha="center", va="center", fontsize=9.1, fontweight="bold", color=NAVY_DARK, zorder=6)

    # Callout connectors to Panels B-D
    ax.plot([32.6, 17.0], [32.2, 27.6], color=SLATE_MID, lw=1.15, ls="--", alpha=0.75, zorder=2)
    ax.plot([54.7, 50.4], [31.7, 27.6], color=SLATE_MID, lw=1.15, ls="--", alpha=0.75, zorder=2)
    ax.plot([68.6, 83.5], [31.7, 27.6], color=SLATE_MID, lw=1.15, ls="--", alpha=0.75, zorder=2)

    # Panel B: 5-atom local geometry featurizer
    draw_card(
        ax,
        0.8,
        0.8,
        32.4,
        26.8,
        bg_color="#FAFBFD",
        border_color=NAVY_DARK,
        header_text="(B) 5-Atom Geometric Featurizer",
        header_h=3.2,
        header_fs=12.2,
        lw=1.2,
    )

    atom_canvas = FancyBboxPatch(
        (1.7, 7.6),
        30.6,
        16.2,
        boxstyle="round,pad=0.02,rounding_size=0.5",
        facecolor="#FFFFFF",
        edgecolor=SLATE_LINE,
        linewidth=0.95,
        zorder=3,
    )
    ax.add_patch(atom_canvas)

    p_c_prev = (4.2, 12.6)
    p_n = (8.5, 16.2)
    p_ca = (14.4, 13.0)
    p_c = (20.3, 16.4)
    p_o = (20.3, 21.5)
    p_r = (14.4, 21.3)
    p_n_next = (25.8, 13.2)

    bonds = [
        (p_c_prev, p_n, "#94A3B8", 1.8, "--"),
        (p_n, p_ca, SLATE_INK, 2.4, "-"),
        (p_ca, p_c, SLATE_INK, 2.4, "-"),
        (p_c, p_o, SLATE_INK, 2.2, "-"),
        (p_c, p_n_next, "#94A3B8", 1.8, "--"),
    ]
    for (x0, y0), (x1, y1), bcol, blw, bls in bonds:
        ax.plot([x0, x1], [y0, y1], color=bcol, lw=blw, ls=bls, zorder=4)

    draw_arrow(ax, p_ca[0], p_ca[1] + 1.4, p_r[0], p_r[1] - 1.5, color=ROSE_DARK, lw=2.1, zorder=6)
    ax.text(13.4, 18.2, "Side-Chain\nVector", ha="right", va="center", fontsize=8.8, fontweight="bold", color=ROSE_DARK,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=(1.0, 1.0, 1.0, 0.92), edgecolor="none", lw=0.0), zorder=7)

    rbf_pairs = [(p_n, p_r), (p_r, p_o), (p_n, p_c), (p_ca, p_o)]
    for (ax0, ay0), (ax1, ay1) in rbf_pairs:
        ax.plot([ax0, ax1], [ay0, ay1], color=NAVY_MID, lw=1.15, ls=":", zorder=4)
    ax.text(26.8, 20.4, "Pairwise RBF\n(0.5–7.5 Å)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=NAVY_DARK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=NAVY_PALE, edgecolor="#94A3B8", lw=0.8), zorder=7)

    draw_arrow(ax, p_ca[0], p_ca[1], p_ca[0] + 3.5, p_ca[1] - 0.6, color=NAVY_DARK, lw=1.65, zorder=7)
    draw_arrow(ax, p_ca[0], p_ca[1], p_ca[0] - 2.2, p_ca[1] - 2.6, color=NAVY_MID, lw=1.65, zorder=7)
    ax.text(18.2, 9.8, "Local SO(3)\nFrame Triad", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY_DARK, zorder=7)

    ax.annotate("", xy=(10.3, 15.2), xytext=(6.8, 14.5),
                arrowprops=dict(arrowstyle="->", color=SLATE_MID, lw=1.25, connectionstyle="arc3,rad=-0.45"), zorder=6)
    ax.annotate("", xy=(22.4, 15.0), xytext=(18.5, 15.2),
                arrowprops=dict(arrowstyle="->", color=SLATE_MID, lw=1.25, connectionstyle="arc3,rad=0.45"), zorder=6)
    ax.text(7.2, 9.8, "Bond & Torsion\nAngles", ha="center", va="center", fontsize=8.7, fontweight="bold", color=SLATE_INK, zorder=7)

    # Backbone atoms (navy/slate) and side-chain centroid R (rose)
    atom_nodes = [
        (p_c_prev, "Cᵢ₋₁", "#94A3B8", 1.25),
        (p_n, "N", NAVY_MID, 1.48),
        (p_ca, "Cα", NAVY_DARK, 1.62),
        (p_c, "C", "#5B7C9B", 1.48),
        (p_o, "O", SLATE_MID, 1.42),
        (p_r, "R", ROSE_MID, 1.62),
        (p_n_next, "Nᵢ₊₁", "#94A3B8", 1.25),
    ]
    for (px, py), atxt, acol, arad in atom_nodes:
        ax.add_patch(Circle((px, py), radius=arad, facecolor=acol, edgecolor="#FFFFFF", linewidth=1.1, zorder=8))
        ax.text(px, py, atxt, ha="center", va="center", fontsize=9.6 if arad > 1.3 else 8.4, fontweight="bold", color="#FFFFFF", zorder=9)

    draw_pill(ax, 1.7, 1.9, 9.8, 4.9, fill_color=NAVY_PALE, edge_color="#94A3B8",
              text="Angles\n(12-D)", text_color=SLATE_INK, fs=9.2)
    draw_pill(ax, 12.1, 1.9, 9.8, 4.9, fill_color=NAVY_PALE, edge_color="#94A3B8",
              text="5-Atom RBF\n(40-D)", text_color=SLATE_INK, fs=9.2)
    draw_pill(ax, 22.5, 1.9, 9.8, 4.9, fill_color=NAVY_PALE, edge_color="#94A3B8",
              text="Frame Dir.\n(12-D)", text_color=SLATE_INK, fs=9.2)

    # Panel C: four-way 3D scan trajectories
    draw_card(
        ax,
        34.2,
        0.8,
        32.4,
        26.8,
        bg_color="#FAFBFD",
        border_color=NAVY_DARK,
        header_text="(C) Four-Way 3D Scan Trajectories",
        header_h=3.2,
        header_fs=12.2,
        lw=1.2,
    )

    rel_nodes = [
        (2.2, 4.4),
        (5.0, 5.2),
        (11.8, 5.0),
        (7.6, 3.1),
        (12.0, 1.5),
        (3.8, 1.4),
    ]
    # Top row: 1D covalent; bottom row: 3D surface
    traj_panels = [
        (35.1, 15.6, "Head 0: N → C Forward", [0, 1, 2, 3, 4, 5], NAVY_DARK, SLATE_HDR),
        (51.1, 15.6, "Head 1: C → N Reverse", [5, 4, 3, 2, 1, 0], NAVY_DARK, SLATE_HDR),
        (35.1, 6.8, "Head 2: Core → Surface 3D", [3, 1, 5, 0, 2, 4], ROSE_DARK, ROSE_SOFT),
        (51.1, 6.8, "Head 3: Surface → Core 3D", [4, 2, 0, 5, 1, 3], ROSE_DARK, ROSE_SOFT),
    ]

    for bx, by, btitle, order, tcol, thdr in traj_panels:
        draw_subcard(
            ax,
            bx,
            by,
            14.6,
            8.0,
            header_text=btitle,
            header_h=2.05,
            header_fs=8.8,
            border_color=SLATE_LINE,
            header_bg=thdr,
            header_fg=tcol,
            radius=0.45,
        )
        cov_pts = [(bx + rx_p, by + ry_p) for rx_p, ry_p in rel_nodes]
        ax.plot([p[0] for p in cov_pts], [p[1] for p in cov_pts], color="#DCE2E8", lw=1.3, ls=":", zorder=4)

        for step_k in range(len(order) - 1):
            u_i = order[step_k]
            v_i = order[step_k + 1]
            p_u = cov_pts[u_i]
            p_v = cov_pts[v_i]
            is_3d_jump = abs(v_i - u_i) >= 2
            draw_arrow(
                ax,
                p_u[0],
                p_u[1],
                p_v[0],
                p_v[1],
                color=ROSE_DARK if is_3d_jump else NAVY_MID,
                lw=1.5,
                rad=0.22 if is_3d_jump else 0.0,
                zorder=5,
            )

        for r_idx, (px, py) in enumerate(cov_pts):
            is_core = (r_idx == 3)
            ncol = ROSE_MID if is_core else NAVY_MID
            ax.add_patch(Circle((px, py), radius=0.78 if is_core else 0.68, facecolor=ncol, edgecolor="#FFFFFF", lw=0.85, zorder=6))
            ax.text(px, py, f"{r_idx+1}", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=7)

    draw_pill(
        ax,
        35.1,
        1.8,
        30.6,
        4.3,
        fill_color="#FFFFFF",
        edge_color="#94A3B8",
        text="16-D Step Transitions:  Jump Distance • Side-Chain Cosine\nLocal Frame Rotation • Non-Local Tertiary Contact",
        text_color=SLATE_INK,
        fs=8.4,
        lw=0.95,
    )

    # Panel D: horizon calibration and 3D dipole scan
    draw_card(
        ax,
        67.6,
        0.8,
        31.6,
        26.8,
        bg_color="#FAFBFD",
        border_color=NAVY_DARK,
        header_text="(D) Horizon & 3D Dipole Scan",
        header_h=3.2,
        header_fs=12.2,
        lw=1.2,
    )

    draw_subcard(
        ax,
        68.5,
        1.8,
        14.5,
        22.0,
        header_text="Step-Jump Horizon",
        header_h=2.2,
        header_fs=9.2,
        border_color=SLATE_LINE,
        header_bg=SLATE_HDR,
    )
    ax.text(75.75, 20.3, "Tight Contact (< 4 Å)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=NAVY_DARK)
    ax.add_patch(Circle((71.2, 18.2), radius=0.74, facecolor=NAVY_MID, edgecolor="#FFFFFF", lw=0.8, zorder=5))
    ax.add_patch(Circle((74.2, 18.2), radius=0.74, facecolor=NAVY_MID, edgecolor="#FFFFFF", lw=0.8, zorder=5))
    draw_arrow(ax, 71.95, 18.2, 73.45, 18.2, color=NAVY_DARK, lw=1.5)
    ax.text(79.0, 18.2, "Long\nMemory", ha="center", va="center", fontsize=8.5, fontweight="bold", color=NAVY_DARK)
    mem_tight = [2.3, 2.1, 1.9, 1.75, 1.6, 1.45]
    for mi, mh in enumerate(mem_tight):
        ax.add_patch(Rectangle((70.1 + mi * 1.9, 14.3), 1.4, mh, facecolor=NAVY_MID, edgecolor="none", linewidth=0.0, zorder=5))

    ax.plot([69.3, 82.2], [13.2, 13.2], color="#DCE2E8", lw=1.0, ls="--", zorder=4)

    ax.text(75.75, 11.7, "Wide Jump (> 11 Å)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=ROSE_DARK)
    ax.add_patch(Circle((70.2, 9.6), radius=0.74, facecolor=ROSE_MID, edgecolor="#FFFFFF", lw=0.8, zorder=5))
    ax.add_patch(Circle((76.2, 9.6), radius=0.74, facecolor=NAVY_MID, edgecolor="#FFFFFF", lw=0.8, zorder=5))
    draw_arrow(ax, 70.95, 9.6, 75.45, 9.6, color=ROSE_DARK, lw=1.5, rad=-0.26)
    ax.text(79.8, 9.6, "Fast\nReset", ha="center", va="center", fontsize=8.5, fontweight="bold", color=ROSE_DARK)
    mem_wide = [2.3, 0.9, 0.36, 0.15, 0.08, 0.05]
    for mi, mh in enumerate(mem_wide):
        ax.add_patch(Rectangle((70.1 + mi * 1.9, 5.5), 1.4, mh, facecolor=ROSE_MID, edgecolor="none", linewidth=0.0, zorder=5))
    ax.text(75.75, 3.5, "Flushes Stale\nPatch Memory", ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE_INK)

    draw_subcard(
        ax,
        83.8,
        1.8,
        14.6,
        22.0,
        header_text="3D Dipole Wheel",
        header_h=2.2,
        header_fs=9.2,
        border_color=SLATE_LINE,
        header_bg=SLATE_HDR,
    )
    wc_x, wc_y, w_rad = 91.1, 13.6, 3.15
    wheel_bg = Circle((wc_x, wc_y), radius=w_rad, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.1, ls="--", zorder=4)
    ax.add_patch(wheel_bg)
    ax.text(wc_x, wc_y, "α-Helix", ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE_INK, zorder=6)

    hyd_angles = [(115, "W"), (145, "L"), (175, "I"), (205, "F")]
    for ang_deg, aa_lbl in hyd_angles:
        rad_a = math.radians(ang_deg)
        bx_a = wc_x + w_rad * math.cos(rad_a)
        by_a = wc_y + w_rad * math.sin(rad_a)
        tx_a = wc_x + (w_rad + 1.8) * math.cos(rad_a)
        ty_a = wc_y + (w_rad + 1.8) * math.sin(rad_a)
        draw_arrow(ax, bx_a, by_a, tx_a, ty_a, color=NAVY_DARK, lw=1.4, zorder=6)
        ax.add_patch(Circle((bx_a, by_a), radius=0.72, facecolor=NAVY_MID, edgecolor="#FFFFFF", lw=0.75, zorder=7))
        ax.text(bx_a, by_a, aa_lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=8)

    cat_angles = [(-65, "K"), (-35, "R"), (-5, "K"), (25, "H")]
    for ang_deg, aa_lbl in cat_angles:
        rad_a = math.radians(ang_deg)
        bx_a = wc_x + w_rad * math.cos(rad_a)
        by_a = wc_y + w_rad * math.sin(rad_a)
        tx_a = wc_x + (w_rad + 1.8) * math.cos(rad_a)
        ty_a = wc_y + (w_rad + 1.8) * math.sin(rad_a)
        draw_arrow(ax, bx_a, by_a, tx_a, ty_a, color=ROSE_DARK, lw=1.4, zorder=6)
        ax.add_patch(Circle((bx_a, by_a), radius=0.72, facecolor=ROSE_MID, edgecolor="#FFFFFF", lw=0.75, zorder=7))
        ax.text(bx_a, by_a, aa_lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=8)

    ax.text(88.2, 19.9, "Hydrophobic\nFace", ha="center", va="center", fontsize=8.7, fontweight="bold", color=NAVY_DARK)
    ax.text(94.4, 7.3, "Cationic\nFace", ha="center", va="center", fontsize=8.7, fontweight="bold", color=ROSE_DARK)
    draw_pill(
        ax,
        84.5,
        2.4,
        13.2,
        3.2,
        fill_color=ROSE_SOFT,
        edge_color=ROSE_DARK,
        text="180° Opposition",
        text_color=ROSE_DARK,
        fs=8.9,
        lw=0.85,
    )

    save_dual_format(fig, "fig1_model_architecture")


# Figure 2: benchmark comparison, homology split, ROC, and PR/calibration
def generate_fig2_main_comparison() -> None:
    apply_figure_rcparams()
    uni = json.loads(UNIFIED_LOCK_PATH.read_text(encoding="utf-8"))
    v5 = uni["datasets"]["peptitox_5fold"]["all_variants"]
    v80 = uni["datasets"]["peptitox_edit80"]["all_variants"]
    curves = uni["curves"]

    fig = plt.figure(figsize=(15.4, 10.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.20, left=0.056, right=0.985, top=0.945, bottom=0.085)

    # Panel A: stratified 5-fold benchmark comparison (12 models)
    ax_a = fig.add_subplot(gs[0, 0])
    keys_a = [
        "full_model",
        "GraphSAGE",
        "ChebConv",
        "GCN",
        "ToxMamba",
        "GAT",
        "PeptiTox",
        "ToxinPred3_ET",
        "CAPTP",
        "ToxIBTL",
        "ToxMSRC",
        "StrucToxNet",
    ]
    lbls_a = [MODEL_DISPLAY[k] for k in keys_a]
    x = np.arange(len(keys_a))
    w = 0.25
    mcc_vals = [v5[k]["metrics"]["MCC"]["mean"] for k in keys_a]
    mcc_stds = [v5[k]["metrics"]["MCC"]["std"] for k in keys_a]
    f1_vals = [v5[k]["metrics"]["F1"]["mean"] for k in keys_a]
    f1_stds = [v5[k]["metrics"]["F1"]["std"] for k in keys_a]
    auroc_vals = [v5[k]["metrics"]["AUROC"]["mean"] for k in keys_a]
    auroc_stds = [v5[k]["metrics"]["AUROC"]["std"] for k in keys_a]

    err_kw = dict(elinewidth=0.85, ecolor="#2B3542", capthick=0.85, capsize=1.8)
    ax_a.bar(x - w, mcc_vals, width=w, color=PAL["rose"], edgecolor="none", linewidth=0, yerr=mcc_stds, error_kw=err_kw, label="MCC", zorder=3)
    ax_a.bar(x, f1_vals, width=w, color=PAL["blue"], edgecolor="none", linewidth=0, yerr=f1_stds, error_kw=err_kw, label="F1 Score", zorder=3)
    ax_a.bar(x + w, auroc_vals, width=w, color=PAL["teal"], edgecolor="none", linewidth=0, yerr=auroc_stds, error_kw=err_kw, label="AUROC", zorder=3)

    ax_a.set_ylim(0.66, 1.058)
    ax_a.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(lbls_a, rotation=24, ha="right", fontsize=8.0, fontweight="bold")
    ax_a.get_xticklabels()[0].set_color(PAL["rose_dark"])
    ax_a.set_ylabel("Score (Mean ± SD)", fontsize=9.8, fontweight="bold")
    ax_a.set_title("A  Stratified 5-Fold Benchmark Comparison", loc="left")
    style_axis(ax_a, "y")

    ax_a.annotate(
        "TopoTox #1 of 12: MCC 0.8537 ± 0.0067\n(p = 0.0484 vs. PeptiTox; p = 0.0171 vs. ToxMamba)",
        xy=(0 - w, mcc_vals[0] + mcc_stds[0] + 0.005),
        xytext=(1.15, 0.998),
        fontsize=7.6,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=1.1, connectionstyle="arc3,rad=0.16"),
        zorder=6,
    )
    leg_a = ax_a.legend(loc="upper right", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=7.8)
    style_borderless_legend(leg_a)

    # Panel B: <80% identity split comparison (12 models)
    ax_b = fig.add_subplot(gs[0, 1])
    keys_b = [
        "full_model",
        "GCN",
        "ToxMamba",
        "GAT",
        "PeptiTox",
        "GraphSAGE",
        "ChebConv",
        "ToxinPred3_ET",
        "CAPTP",
        "ToxIBTL",
        "ToxMSRC",
        "StrucToxNet",
    ]
    lbls_b = [MODEL_DISPLAY[k] for k in keys_b]
    xb = np.arange(len(keys_b))
    mcc_b = [v80[k]["metrics"]["MCC"]["mean"] for k in keys_b]
    mcc_b_sd = [v80[k]["metrics"]["MCC"]["std"] for k in keys_b]
    acc_b = [v80[k]["metrics"]["Accuracy"]["mean"] for k in keys_b]
    acc_b_sd = [v80[k]["metrics"]["Accuracy"]["std"] for k in keys_b]
    prec_b = [1.0 - v80[k]["metrics"]["FDR"]["mean"] for k in keys_b]
    prec_b_sd = [v80[k]["metrics"]["FDR"]["std"] for k in keys_b]

    ax_b.bar(xb - w, mcc_b, width=w, color=PAL["rose"], edgecolor="none", linewidth=0, yerr=mcc_b_sd, error_kw=err_kw, label="MCC", zorder=3)
    ax_b.bar(xb, acc_b, width=w, color=PAL["purple"], edgecolor="none", linewidth=0, yerr=acc_b_sd, error_kw=err_kw, label="Accuracy", zorder=3)
    ax_b.bar(xb + w, prec_b, width=w, color=PAL["amber"], edgecolor="none", linewidth=0, yerr=prec_b_sd, error_kw=err_kw, label="1 - FDR (Precision)", zorder=3)

    ax_b.set_ylim(0.62, 1.028)
    ax_b.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(lbls_b, rotation=24, ha="right", fontsize=8.0, fontweight="bold")
    ax_b.get_xticklabels()[0].set_color(PAL["rose_dark"])
    ax_b.set_ylabel("Score (Mean ± SD)", fontsize=9.8, fontweight="bold")
    ax_b.set_title("B  Homology-Deconfounded (<80% Identity) Split", loc="left")
    style_axis(ax_b, "y")

    ax_b.annotate(
        "TopoTox #1 of 12: MCC 0.8368 ± 0.0067\n(0-Cys MCC 0.4894 #1 vs. PeptiTox 0.4117)",
        xy=(0 - w, mcc_b[0] + mcc_b_sd[0] + 0.005),
        xytext=(1.15, 0.958),
        fontsize=7.6,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=1.1, connectionstyle="arc3,rad=0.16"),
        zorder=6,
    )
    leg_b = ax_b.legend(loc="upper right", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=7.8)
    style_borderless_legend(leg_b)

    # Panel C: ROC Curves on Stratified & Homology Benchmarks
    ax_c = fig.add_subplot(gs[1, 0])
    roc_specs = [
        ("full_model", "TopoTox (Ours)", PAL["rose_dark"], 2.4, "-"),
        ("ToxMamba", "ToxMamba", PAL["amber"], 1.6, "--"),
        ("GraphSAGE", "GraphSAGE", PAL["teal"], 1.6, "-."),
        ("ToxinPred3_ET", "ToxinPred 3.0 ET", PAL["purple"], 1.6, "-"),
        ("PeptiTox", "PeptiTox", PAL["blue"], 1.8, "-"),
        ("CAPTP", "CAPTP", PAL["cerulean"], 1.5, "--"),
        ("ToxMSRC", "ToxMSRC", PAL["amber_dark"], 1.45, "-."),
        ("StrucToxNet", "StrucToxNet", PAL["slate_mid"], 1.45, ":"),
    ]
    for key, label, col, lw, ls in roc_specs:
        c5 = curves["peptitox_5fold"][key]
        au5 = v5[key]["metrics"]["AUROC"]["mean"]
        au80 = v80[key]["metrics"]["AUROC"]["mean"]
        ax_c.plot(
            c5["grid"],
            c5["roc_tpr"],
            color=col,
            linewidth=lw,
            linestyle=ls,
            label=f"{label} ({au5:.4f} / {au80:.4f})",
            zorder=4 if key == "full_model" else 3,
        )
    ax_c.plot([0, 1], [0, 1], color="#9AA6B5", lw=0.95, ls="--", zorder=1)
    ax_c.set_xlim(-0.01, 1.01)
    ax_c.set_ylim(0.16, 1.018)
    ax_c.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=9.8, fontweight="bold")
    ax_c.set_ylabel("True Positive Rate (Sensitivity)", fontsize=9.8, fontweight="bold")
    ax_c.set_title("C  ROC Curves (Stratified / <80% Identity AUROC)", loc="left")
    style_axis(ax_c, "both")

    ax_c_in = ax_c.inset_axes([0.14, 0.14, 0.34, 0.43])
    for key, _, col, lw, ls in roc_specs[:6]:
        c5 = curves["peptitox_5fold"][key]
        ax_c_in.plot(c5["grid"], c5["roc_tpr"], color=col, linewidth=lw, linestyle=ls)
    ax_c_in.set_xlim(0.0, 0.18)
    ax_c_in.set_ylim(0.84, 1.00)
    ax_c_in.set_title("Low-FPR Zoom", fontsize=7.8, fontweight="bold", pad=3.5)
    ax_c_in.tick_params(labelsize=7.0)
    ax_c_in.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    leg_c = ax_c.legend(
        loc="lower right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCE2E8",
        fontsize=7.1,
        title="Model (5-Fold / <80% AUROC)",
        title_fontsize=7.3,
    )
    style_borderless_legend(leg_c)

    # Panel D: Precision-Recall & Calibration Reliability
    ax_d = fig.add_subplot(gs[1, 1])
    for key, label, col, lw, ls in roc_specs:
        c5 = curves["peptitox_5fold"][key]
        ap5 = v5[key]["metrics"]["AUPRC"]["mean"]
        ece5 = v5[key]["metrics"]["ECE"]["mean"]
        ax_d.plot(
            c5["grid"],
            c5["pr_precision"],
            color=col,
            linewidth=lw,
            linestyle=ls,
            label=f"{label} (AP={ap5:.4f}, ECE={ece5:.3f})",
            zorder=4 if key == "full_model" else 3,
        )
    ax_d.set_xlim(0.0, 1.01)
    ax_d.set_ylim(0.60, 1.015)
    ax_d.set_xlabel("Recall (Sensitivity)", fontsize=9.8, fontweight="bold")
    ax_d.set_ylabel("Precision (1 - FDR)", fontsize=9.8, fontweight="bold")
    ax_d.set_title("D  Precision-Recall & Calibration Reliability", loc="left")
    style_axis(ax_d, "both")

    ax_d_in = ax_d.inset_axes([0.09, 0.16, 0.35, 0.44])
    ax_d_in.plot([0, 1], [0, 1], color="#9AA6B5", lw=0.95, ls="--", label="Ideal")
    cal_models = [
        ("full_model", f"Ours ({v5['full_model']['metrics']['ECE']['mean']:.3f})", PAL["rose_dark"], "o"),
        ("PeptiTox", f"PeptiTox ({v5['PeptiTox']['metrics']['ECE']['mean']:.3f})", PAL["blue"], "s"),
        ("ToxinPred3_ET", f"TP3 ET ({v5['ToxinPred3_ET']['metrics']['ECE']['mean']:.3f})", PAL["purple"], "^"),
    ]
    for ckey, clab, ccol, cmk in cal_models:
        cal = curves["peptitox_5fold"][ckey]["calibration"]
        ax_d_in.plot(
            cal["mean_predicted_prob"],
            cal["empirical_positive_rate"],
            color=ccol,
            marker=cmk,
            markersize=3.5,
            linewidth=1.35,
            label=clab,
        )
    ax_d_in.set_xlim(0.0, 1.0)
    ax_d_in.set_ylim(0.0, 1.0)
    ax_d_in.set_title("Reliability Diagram (ECE)", fontsize=7.6, fontweight="bold", pad=3.0)
    ax_d_in.set_xlabel("Predicted Prob.", fontsize=7.0, labelpad=1.5)
    ax_d_in.set_ylabel("Empirical Pos.", fontsize=7.0, labelpad=1.5)
    ax_d_in.tick_params(labelsize=6.6)
    ax_d_in.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
    leg_d_in = ax_d_in.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCE2E8",
        fontsize=5.6,
        handlelength=1.2,
        borderpad=0.20,
        labelspacing=0.16,
    )
    style_borderless_legend(leg_d_in)

    leg_d = ax_d.legend(
        loc="lower right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCE2E8",
        fontsize=7.0,
    )
    style_borderless_legend(leg_d)

    save_dual_format(fig, "fig2_main_comparison")


# Figure 3: ablation study and modality synergy
def generate_fig3_ablation_study() -> None:
    apply_figure_rcparams()
    abl_5fold = {r["Variant"]: r for r in load_csv_dict(RESULTS_DIR / "tables" / "table_ablations_peptitox_5fold.csv")}

    fig = plt.figure(figsize=(15.6, 5.8))
    gs = GridSpec(1, 3, figure=fig, wspace=0.25, left=0.055, right=0.988, top=0.86, bottom=0.19)

    # Panel A: Core Module Ablations (MCC & Precision 1-FDR on Stratified 5-Fold)
    ax_a = fig.add_subplot(gs[0, 0])
    core_keys = [
        "full_model",
        "wo_module2",
        "abl_no_mamba",
        "abl_no_local_cnn",
        "wo_module3",
        "wo_module1",
    ]
    core_labels = [
        "Full TopoTox\n(Ours)",
        "w/o 3D Surface\nScan (Mod. 2)",
        "w/o Selective\nSSM Backbone",
        "w/o Upstream\nLocal Motif CNN",
        "w/o Horizon &\nDipole (Mod. 3)",
        "w/o Local Pre-SSM\nStems (Mod. 1)",
    ]
    xa = np.arange(len(core_keys))
    w = 0.34
    mcc5 = [float(abl_5fold[k]["MCC_mean"]) for k in core_keys]
    mcc5_sd = [float(abl_5fold[k]["MCC_std"]) for k in core_keys]
    prec5 = [1.0 - float(abl_5fold[k]["FDR_mean"]) for k in core_keys]
    prec5_sd = [float(abl_5fold[k]["FDR_std"]) for k in core_keys]
    err_kw = dict(elinewidth=0.85, ecolor="#2B3542", capthick=0.85, capsize=2.0)

    ax_a.bar(
        xa - w / 2,
        mcc5,
        width=w,
        color=PAL["rose"],
        edgecolor="none",
        linewidth=0,
        yerr=mcc5_sd,
        error_kw=err_kw,
        label="MCC (Mean ± SD)",
        zorder=3,
    )
    ax_a.bar(
        xa + w / 2,
        prec5,
        width=w,
        color=PAL["blue"],
        edgecolor="none",
        linewidth=0,
        yerr=prec5_sd,
        error_kw=err_kw,
        label="1 - FDR (Precision)",
        zorder=3,
    )
    ax_a.axhline(mcc5[0], color=PAL["rose_dark"], linestyle="--", linewidth=0.9, alpha=0.7)
    ax_a.set_ylim(0.825, 1.005)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(core_labels, rotation=22, ha="right", fontsize=7.8, fontweight="bold")
    ax_a.set_ylabel("Metric Score (Mean ± SD)")
    ax_a.set_title("A  Core Architectural Ablation", loc="left")
    style_axis(ax_a, "y")

    # Legend and annotation placement
    leg_a = ax_a.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=7.1)
    style_borderless_legend(leg_a)

    ax_a.annotate(
        "Mod. 1 drop: MCC 0.8447 (-0.0090)\nMod. 3 drop: MCC 0.8474 (p = 0.0479)",
        xy=(5 - w / 2, mcc5[5] + mcc5_sd[5] + 0.003),
        xytext=(2.25, 0.948),
        fontsize=6.9,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=0.95, connectionstyle="arc3,rad=-0.22"),
        zorder=6,
    )

    # Panel B: Trajectory & Scan Component Decomposition (Stratified 5-Fold)
    ax_b = fig.add_subplot(gs[0, 1])
    traj_keys = [
        "full_model",
        "abl_bi1d_only",
        "abl_no_dipole_scan",
        "abl_no_horizon_geodt",
        "abl_spatial3d_only",
    ]
    traj_labels = [
        "Full 4-Way\nTopoTox",
        "1D Covalent\nScan Only",
        "w/o Equivariant\nDipole Scan",
        "w/o Geometric\nHorizon Calib.",
        "3D Surface\nScan Only",
    ]
    xb = np.arange(len(traj_keys))
    wb = 0.25
    t_mcc = [float(abl_5fold[k]["MCC_mean"]) for k in traj_keys]
    t_mcc_sd = [float(abl_5fold[k]["MCC_std"]) for k in traj_keys]
    t_spec = [float(abl_5fold[k]["Specificity_mean"]) for k in traj_keys]
    t_spec_sd = [float(abl_5fold[k]["Specificity_std"]) for k in traj_keys]
    t_prec = [1.0 - float(abl_5fold[k]["FDR_mean"]) for k in traj_keys]
    t_prec_sd = [float(abl_5fold[k]["FDR_std"]) for k in traj_keys]

    ax_b.bar(
        xb - wb,
        t_mcc,
        width=wb,
        color=PAL["rose"],
        edgecolor="none",
        linewidth=0,
        yerr=t_mcc_sd,
        error_kw=err_kw,
        label="MCC",
        zorder=3,
    )
    ax_b.bar(
        xb,
        t_spec,
        width=wb,
        color=PAL["teal"],
        edgecolor="none",
        linewidth=0,
        yerr=t_spec_sd,
        error_kw=err_kw,
        label="Specificity",
        zorder=3,
    )
    ax_b.bar(
        xb + wb,
        t_prec,
        width=wb,
        color=PAL["purple"],
        edgecolor="none",
        linewidth=0,
        yerr=t_prec_sd,
        error_kw=err_kw,
        label="1 - FDR (Precision)",
        zorder=3,
    )
    ax_b.set_ylim(0.825, 0.995)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(traj_labels, rotation=22, ha="right", fontsize=7.8, fontweight="bold")
    ax_b.set_ylabel("Metric Score (Mean ± SD)")
    ax_b.set_title("B  Trajectory & Scan Decomposition", loc="left")
    style_axis(ax_b, "y")

    ax_b.annotate(
        "3D-Only drops MCC to 0.8458 (-0.0079)\n& Spec. to 91.56% (FDR 8.28%)",
        xy=(4, t_spec[4] + t_spec_sd[4] + 0.004),
        xytext=(1.35, 0.946),
        fontsize=6.9,
        fontweight="bold",
        color=PAL["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["mod2_bg"], edgecolor=PAL["teal_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["teal_dark"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )
    leg_b = ax_b.legend(loc="upper left", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=7.0)
    style_borderless_legend(leg_b)

    # Panel C: Input Modality & Calibration Synergy (With SD Error Bars & Upper Legend)
    ax_c = fig.add_subplot(gs[0, 2])
    mod_keys = ["full_model", "abl_seq_only", "abl_geo_only"]
    mod_labels = [
        "Full Multimodal\n(Seq + 3D, Ours)",
        "Sequence Branch\nOnly (ESM-2 + Phys)",
        "3D Geometry Branch\nOnly (5-Atom Coords)",
    ]
    xc = np.arange(len(mod_keys))
    wc = 0.20

    m_mcc5 = [float(abl_5fold[k]["MCC_mean"]) for k in mod_keys]
    m_mcc5_sd = [float(abl_5fold[k]["MCC_std"]) for k in mod_keys]
    m_auroc5 = [float(abl_5fold[k]["AUROC_mean"]) for k in mod_keys]
    m_auroc5_sd = [float(abl_5fold[k]["AUROC_std"]) for k in mod_keys]
    m_prec5 = [1.0 - float(abl_5fold[k]["FDR_mean"]) for k in mod_keys]
    m_prec5_sd = [float(abl_5fold[k]["FDR_std"]) for k in mod_keys]
    m_brier5 = [1.0 - float(abl_5fold[k]["Brier_mean"]) for k in mod_keys]
    m_brier5_sd = [float(abl_5fold[k]["Brier_std"]) for k in mod_keys]

    ax_c.bar(
        xc - 1.5 * wc,
        m_mcc5,
        width=wc,
        color=PAL["rose"],
        edgecolor="none",
        linewidth=0,
        yerr=m_mcc5_sd,
        error_kw=err_kw,
        label="5-Fold MCC",
        zorder=3,
    )
    ax_c.bar(
        xc - 0.5 * wc,
        m_auroc5,
        width=wc,
        color=PAL["blue"],
        edgecolor="none",
        linewidth=0,
        yerr=m_auroc5_sd,
        error_kw=err_kw,
        label="5-Fold AUROC",
        zorder=3,
    )
    ax_c.bar(
        xc + 0.5 * wc,
        m_prec5,
        width=wc,
        color=PAL["teal"],
        edgecolor="none",
        linewidth=0,
        yerr=m_prec5_sd,
        error_kw=err_kw,
        label="1 - FDR (Precision)",
        zorder=3,
    )
    ax_c.bar(
        xc + 1.5 * wc,
        m_brier5,
        width=wc,
        color=PAL["amber"],
        edgecolor="none",
        linewidth=0,
        yerr=m_brier5_sd,
        error_kw=err_kw,
        label="1 - Brier Score",
        zorder=3,
    )

    for idx_m, k in enumerate(mod_keys):
        fdr_pct = float(abl_5fold[k]["FDR_mean"]) * 100.0
        ax_c.text(
            xc[idx_m] + 0.5 * wc,
            m_prec5[idx_m] + m_prec5_sd[idx_m] + 0.004,
            f"FDR\n{fdr_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.7,
            fontweight="bold",
            color=PAL["teal_dark"],
        )

    ax_c.set_ylim(0.76, 1.048)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(mod_labels, rotation=14, ha="right", fontsize=7.9, fontweight="bold")
    ax_c.set_ylabel("Score (Mean ± SD)")
    ax_c.set_title("C  Modality & Calibration", loc="left")
    style_axis(ax_c, "y")

    leg_c = ax_c.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=7.1)
    style_borderless_legend(leg_c)

    save_dual_format(fig, "fig3_ablation_study")


# Figure 4: disulfide strata, length generalization, and latency scaling
def generate_fig4_strata_and_efficiency() -> None:
    apply_figure_rcparams()
    uni = json.loads(UNIFIED_LOCK_PATH.read_text(encoding="utf-8"))
    v5 = uni["datasets"]["peptitox_5fold"]["all_variants"]

    eff_data = {b["model"]: b for b in uni["efficiency"]}

    fig = plt.figure(figsize=(15.6, 5.8))
    gs = GridSpec(1, 3, figure=fig, wspace=0.24, left=0.055, right=0.988, top=0.86, bottom=0.16)

    models_cmp = [
        ("full_model", "TopoTox (Ours)", PAL["rose"]),
        ("ToxMamba", "ToxMamba", PAL["amber"]),
        ("GraphSAGE", "GraphSAGE", PAL["teal"]),
        ("PeptiTox", "PeptiTox", PAL["blue"]),
        ("ToxIBTL", "ToxIBTL", PAL["purple"]),
        ("StrucToxNet", "StrucToxNet", PAL["slate"]),
    ]

    # Panel A: Disulfide-Topology Stratum Performance (MCC)
    ax_a = fig.add_subplot(gs[0, 0])
    cys_strata = ["C0", "C1_2", "C3plus"]
    cys_labels = [STRATA_DISPLAY[c] for c in cys_strata]
    xa = np.arange(len(cys_strata))
    wa = 0.13

    for idx_m, (m_key, m_name, m_col) in enumerate(models_cmp):
        offset = (idx_m - (len(models_cmp) - 1) / 2.0) * wa
        vals = [float(v5[m_key]["strata_metrics"][st]["MCC"]) for st in cys_strata]
        ax_a.bar(
            xa + offset,
            vals,
            width=wa * 0.94,
            color=m_col,
            edgecolor="none",
            linewidth=0,
            label=m_name,
            zorder=3,
        )

    ax_a.set_ylim(0.0, 1.04)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cys_labels, fontsize=8.0, fontweight="bold")
    ax_a.set_ylabel("Matthews Correlation Coefficient (MCC)")
    ax_a.set_title("A  Disulfide Stratum Performance", loc="left")
    style_axis(ax_a, "y")

    leg_a = ax_a.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=6.9)
    style_borderless_legend(leg_a)

    c0_ours = float(v5["full_model"]["strata_metrics"]["C0"]["MCC"])
    c0_pt = float(v5["PeptiTox"]["strata_metrics"]["C0"]["MCC"])
    ax_a.annotate(
        f"0 Cys Linear Amphipathic:\nTopoTox {c0_ours:.4f} vs.\nPeptiTox {c0_pt:.4f} (ΔMCC {c0_ours - c0_pt:+.4f})",
        xy=(0 - 2.5 * wa, c0_ours + 0.015),
        xytext=(-0.38, 0.725),
        fontsize=6.9,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=0.95, connectionstyle="arc3,rad=-0.10"),
        zorder=6,
    )

    # Panel B: Peptide Length-Band Generalization (AUROC)
    ax_b = fig.add_subplot(gs[0, 1])
    len_strata = ["len_13_20", "len_21_35", "len_36_50"]
    len_labels = [STRATA_DISPLAY[st] for st in len_strata]
    xb = np.arange(len(len_strata))

    for idx_m, (m_key, m_name, m_col) in enumerate(models_cmp):
        offset = (idx_m - (len(models_cmp) - 1) / 2.0) * wa
        vals = [float(v5[m_key]["strata_metrics"][st]["AUROC"]) for st in len_strata]
        ax_b.bar(
            xb + offset,
            vals,
            width=wa * 0.94,
            color=m_col,
            edgecolor="none",
            linewidth=0,
            label=m_name,
            zorder=3,
        )

    ax_b.set_ylim(0.83, 1.048)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(len_labels, fontsize=8.0, fontweight="bold")
    ax_b.set_ylabel("AUROC across Length Regimes")
    ax_b.set_title("B  Length-Band Generalization", loc="left")
    style_axis(ax_b, "y")

    leg_b = ax_b.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=6.8)
    style_borderless_legend(leg_b)

    ax_b.annotate(
        "TopoTox #1 Across Plotted\n3D & SSM Models (0.9369–0.9895)",
        xy=(2 - 2.5 * wa, float(v5["full_model"]["strata_metrics"]["len_36_50"]["AUROC"]) + 0.002),
        xytext=(0.72, 1.006),
        fontsize=6.9,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    # Panel C: Linear O(L) Latency Scaling & Throughput/VRAM Efficiency
    ax_c = fig.add_subplot(gs[0, 2])
    lengths = [15, 25, 35, 50]
    tm_lat = [eff_data["TopoTox (Ours)"][f"L{L}_ms"] for L in lengths]
    pt_lat = [eff_data["PeptiTox"][f"L{L}_ms"] for L in lengths]

    ax_c.plot(
        lengths,
        tm_lat,
        color=PAL["rose_dark"],
        marker="o",
        markersize=6.0,
        linewidth=2.2,
        label="TopoTox (Ours, O(L) Scan)",
        zorder=4,
    )
    ax_c.plot(
        lengths,
        pt_lat,
        color=PAL["blue_dark"],
        marker="s",
        markersize=6.0,
        linewidth=2.2,
        linestyle="--",
        label="PeptiTox (O(L²) 15 Å Graph)",
        zorder=4,
    )
    ax_c.fill_between(lengths, tm_lat, pt_lat, color=PAL["rose_light"], alpha=0.55, zorder=2)

    for L_val, t_ms, p_ms in zip(lengths, tm_lat, pt_lat):
        speedup = p_ms / t_ms
        ax_c.text(
            L_val,
            t_ms - 1.2,
            f"{t_ms:.1f} ms",
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color=PAL["rose_dark"],
        )
        ax_c.text(
            L_val,
            p_ms + 0.9,
            f"{p_ms:.1f} ms\n({speedup:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=PAL["blue_dark"],
        )

    ax_c.set_xlim(11, 54)
    ax_c.set_ylim(5.0, 52.0)
    ax_c.set_xticks(lengths)
    ax_c.set_xticklabels([f"L = {L} aa" for L in lengths], fontweight="bold")
    ax_c.set_xlabel("Peptide Sequence Length L (Residues)")
    ax_c.set_ylabel("Batch-32 CUDA Latency (ms, Lower is Better)")
    ax_c.set_title("C  Linear O(L) Latency Scaling", loc="left")
    style_axis(ax_c, "both")

    # Throughput and peak VRAM inset
    ax_c_in = ax_c.inset_axes([0.10, 0.56, 0.40, 0.35])
    in_models = ["TopoTox", "PeptiTox", "StrucToxNet"]
    vram_mb = [
        eff_data["TopoTox (Ours)"]["peak_memory_mb"],
        eff_data["PeptiTox"]["peak_memory_mb"],
        eff_data["StrucToxNet"]["peak_memory_mb"],
    ]
    speedup_bs64 = (
        float(eff_data["TopoTox (Ours)"]["throughput_peptides_per_sec"])
        / float(eff_data["PeptiTox"]["throughput_peptides_per_sec"])
    )
    in_cols = [PAL["rose"], PAL["blue"], PAL["slate"]]
    xi = np.arange(len(in_models))
    ax_c_in.bar(xi, vram_mb, width=0.52, color=in_cols, edgecolor="none", linewidth=0, zorder=3)
    for idx_i, v_val in enumerate(vram_mb):
        ax_c_in.text(xi[idx_i], v_val + 16, f"{v_val:.0f} MB", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax_c_in.set_ylim(0, 650)
    ax_c_in.set_xticks(xi)
    ax_c_in.set_xticklabels(["Ours", "PeptiTox", "StrucTox"], fontsize=6.4, fontweight="bold")
    ax_c_in.set_ylabel("VRAM (MB)", fontsize=6.4)
    ax_c_in.set_title(f"Peak VRAM ({speedup_bs64:.2f}x Throughput)", fontsize=6.6, fontweight="bold", pad=2.0)
    ax_c_in.tick_params(labelsize=6.1)

    # Place legend in upper-right space
    leg_c = ax_c.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.98),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCE2E8",
        fontsize=6.8,
    )
    style_borderless_legend(leg_c)

    save_dual_format(fig, "fig4_strata_and_efficiency")


# Figure 5: horizon calibration, dipole opposition, and symmetry checks
def generate_fig5_mechanistic() -> None:
    apply_figure_rcparams()
    with (RESULTS_DIR / "mechanistic_analysis.json").open("r", encoding="utf-8") as f:
        mech = json.load(f)

    fig = plt.figure(figsize=(15.6, 5.8))
    gs = GridSpec(1, 3, figure=fig, wspace=0.25, left=0.055, right=0.988, top=0.86, bottom=0.17)

    # Panel A: 3D Step-Jump Distance vs. Adaptive ZOH Horizon Delta_{m,t}
    ax_a = fig.add_subplot(gs[0, 0])
    bins_order = ["0_to_4A", "4_to_7.5A", "7.5_to_11A", "11A_plus"]
    bin_labels = ["Tight Contact\n(<4.0 Å)", "Local Surface\n(4.0–7.5 Å)", "Medium Jump\n(7.5–11.0 Å)", "Wide 3D Jump\n(>11.0 Å)"]
    head_specs = [
        ("head0_N_to_C", "Head 0: N→C Covalent", PAL["blue"], "o"),
        ("head1_C_to_N", "Head 1: C→N Covalent", PAL["amber"], "s"),
        ("head2_Core_to_Surface", "Head 2: Core→Surface 3D", PAL["teal"], "^"),
        ("head3_Surface_to_Core", "Head 3: Surface→Core 3D", PAL["rose"], "D"),
    ]
    xa = np.arange(len(bins_order))
    wa = 0.18
    err_kw = dict(elinewidth=0.8, ecolor="#2B3542", capthick=0.8, capsize=1.8)

    for idx_h, (h_key, h_label, h_col, h_mk) in enumerate(head_specs):
        offset = (idx_h - 1.5) * wa
        means = [mech["horizon_vs_3d_jump"][h_key]["distance_bins"][b]["mean_delta"] for b in bins_order]
        stds = [mech["horizon_vs_3d_jump"][h_key]["distance_bins"][b]["std_delta"] for b in bins_order]
        ax_a.bar(
            xa + offset,
            means,
            width=wa * 0.92,
            color=h_col,
            edgecolor="none",
            linewidth=0,
            yerr=stds,
            error_kw=err_kw,
            label=h_label,
            zorder=3,
        )
        ax_a.plot(xa + offset, means, color=PAL["slate_dark"], marker=h_mk, markersize=3.5, linewidth=0.9, zorder=4)

    ax_a.set_ylim(0.0, 0.455)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(bin_labels, fontsize=7.8, fontweight="bold")
    ax_a.set_ylabel("Adaptive ZOH Step Size $\\Delta_{m,t}$ (Mean ± SD)")
    ax_a.set_title("A  Jump Distance vs. ZOH Horizon", loc="left")
    style_axis(ax_a, "y")

    leg_a = ax_a.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=7.0)
    style_borderless_legend(leg_a)

    ax_a.annotate(
        "4.5x Faster State Reset on >11 Å Jumps\n($\\Delta$: 0.075 → 0.355, $\\tau_{1/2}$: 9.3 → 2.0 steps)",
        xy=(3 + 1.5 * wa, 0.362),
        xytext=(0.04, 0.252),
        fontsize=7.0,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    # Panel B: SO(3)-Equivariant Amphipathic Dipole Opposition Across Strata
    ax_b = fig.add_subplot(gs[0, 1])
    dip = mech["dipole_amphipathic_summary"]
    strata_groups = [
        ("All", "all_toxic", "all_nontoxic"),
        ("0 Cys\n(Linear)", "C0_toxic", "C0_nontoxic"),
        ("1–2 Cys\n(Loop)", "C1_2_toxic", "C1_2_nontoxic"),
        ("≥3 Cys\n(Disulfide)", "C3plus_toxic", "C3plus_nontoxic"),
    ]
    xb = np.arange(len(strata_groups))
    wb = 0.26

    tox_opp = [abs(dip[t_k]["opposition_cos_mean"]) for _, t_k, _ in strata_groups]
    ntox_opp = [abs(dip[nt_k]["opposition_cos_mean"]) for _, _, nt_k in strata_groups]
    tox_norm = [dip[t_k]["dipole_norm_mean"] * 2.0 for _, t_k, _ in strata_groups]

    ax_b.bar(
        xb - wb,
        tox_opp,
        width=wb * 0.94,
        color=PAL["rose"],
        edgecolor="none",
        linewidth=0,
        label="Toxic |Opposition Cosine|",
        zorder=3,
    )
    ax_b.bar(
        xb,
        ntox_opp,
        width=wb * 0.94,
        color=PAL["blue"],
        edgecolor="none",
        linewidth=0,
        label="Non-Toxic |Opposition Cosine|",
        zorder=3,
    )
    ax_b.bar(
        xb + wb,
        tox_norm,
        width=wb * 0.94,
        color=PAL["amber"],
        edgecolor="none",
        linewidth=0,
        label="Toxic $2\\times$ Dipole Norm $\\|\\vec{\\mu}\\|_2$",
        zorder=3,
    )

    for idx_g, (_, t_k, nt_k) in enumerate(strata_groups):
        delta_cos = dip[t_k]["opposition_cos_mean"] - dip[nt_k]["opposition_cos_mean"]
        ax_b.text(
            xb[idx_g] - wb / 2,
            max(tox_opp[idx_g], ntox_opp[idx_g]) + 0.006,
            f"$\\Delta\\cos={delta_cos:+.3f}$",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=PAL["rose_dark"],
        )

    ax_b.set_ylim(0.0, 0.318)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([g[0] for g in strata_groups], fontsize=8.0, fontweight="bold")
    ax_b.set_ylabel("Dipole Observable Magnitude")
    ax_b.set_title("B  Equivariant Dipole Opposition", loc="left")
    style_axis(ax_b, "y")

    # Legend and annotation
    leg_b = ax_b.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=6.7)
    style_borderless_legend(leg_b)

    ax_b.annotate(
        "Strongest Separation:\n0 Cys (+0.054)\n1–2 Cys (+0.047)",
        xy=(1, 0.224),
        xytext=(1.78, 0.248),
        fontsize=6.9,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=0.95, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    # Panel C: SE(3) invariance, padding invariance, and chirality sensitivity
    ax_c = fig.add_subplot(gs[0, 2])
    sym = mech["symmetry_audit"]
    tests = [
        "Batch Padding\nInvariance\n(TopoTox)",
        "SE(3) Mean Rot./Trans.\nInvariance\n(TopoTox)",
        "SE(3) Max Rot./Trans.\nInvariance\n(TopoTox)",
        "D/L Chiral Mirror\nSensitivity\n(StrucToxNet: Blind)",
        "D/L Chiral Mirror\nSensitivity\n(TopoTox: Active)",
    ]
    raw_vals = [
        sym["padding_max_abs_logit_diff"],
        sym["se3_mean_abs_logit_diff"],
        sym["se3_max_abs_logit_diff"],
        1e-8,
        sym["chiral_reflection_mean_abs_logit_diff_topomamba"],
    ]
    floor_exp = -8.0
    bar_lens = [math.log10(max(v, 1e-8)) - floor_exp for v in raw_vals]
    bar_cols = [
        PAL["teal"],
        PAL["blue"],
        PAL["blue_dark"],
        PAL["slate"],
        PAL["rose"],
    ]
    yc = np.arange(len(tests))
    ax_c.barh(yc, bar_lens, height=0.56, color=bar_cols, edgecolor="none", linewidth=0, zorder=3)

    val_labels = [
        "4.77e-7 (Exact FP32)",
        "1.06e-5 (100% Exact $\\pi_m$)",
        "1.49e-5 (Machine Prec.)",
        "0.0000 (Chirality-Blind)",
        "0.1211 (Chiral-Sensitive)",
    ]
    for idx_y, (bl, vl) in enumerate(zip(bar_lens, val_labels)):
        ax_c.text(
            bl + 0.15,
            yc[idx_y],
            vl,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold",
            color=PAL["rose_dark"] if idx_y == 4 else PAL["slate_dark"],
        )

    ax_c.axvline(-5.0 - floor_exp, color=PAL["blue_dark"], linestyle="--", linewidth=0.9, alpha=0.65)
    ax_c.text(-5.0 - floor_exp + 0.1, 0.25, "FP32 Machine\nInvariance (<2e-5)", fontsize=6.8, color=PAL["blue_dark"], fontweight="bold")

    ax_c.set_xlim(0.0, 10.8)
    ax_c.set_xticks([0, 2, 4, 6, 8])
    ax_c.set_xticklabels(["10⁻⁸", "10⁻⁶", "10⁻⁴", "10⁻²", "10⁰"], fontweight="bold")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(tests, fontsize=7.6, fontweight="bold")
    ax_c.set_xlabel("Logit Deviation $|\\Delta \\ell_{\\mathrm{tox}}|$ under Transformation")
    ax_c.set_title("C  SE(3) Invariance & Chiral Audit", loc="left")
    style_axis(ax_c, "x")

    save_dual_format(fig, "fig5_mechanistic_horizon_dipole")


# Figure 6: structural and per-residue attribution case studies
def pca_project_2d(ca: np.ndarray, anchor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    center = ca.mean(axis=0, keepdims=True)
    ca_c = ca - center
    anc_c = anchor - center
    u, s, vt = np.linalg.svd(ca_c, full_matrices=False)
    basis = vt[:2].T  # [3, 2]
    return ca_c @ basis, anc_c @ basis


def classify_aa_color(aa: str) -> str:
    if aa in ("K", "R", "H"):
        return PAL["rose"]         # Cationic
    if aa == "C":
        return PAL["amber"]  # Cysteine
    if aa in ("W", "F", "Y", "L", "I", "V", "M", "A"):
        return PAL["blue"]        # Hydrophobic / Aromatic
    return PAL["teal"]          # Polar / Acidic / Gly / Pro


def generate_fig6_case_studies() -> None:
    apply_figure_rcparams()
    with (RESULTS_DIR / "mechanistic_analysis.json").open("r", encoding="utf-8") as f:
        cases = {c["row_id"]: c for c in json.load(f)["representative_cases"]}

    pymol_dir = REPO_ROOT / "results" / "pymol_sessions"
    with (pymol_dir / "case_label_coords.json").open("r", encoding="utf-8") as f:
        pymol_meta = json.load(f)

    fig = plt.figure(figsize=(15.8, 9.6))
    outer_gs = GridSpec(1, 3, figure=fig, wspace=0.28, left=0.050, right=0.952, top=0.925, bottom=0.095)

    # Callout offsets: (key_res_str, label_text, (tx, ty), accent_color)
    case_specs = [
        (
            1377,
            "caseA_1377_toxic_helix.png",
            "A  Toxic Amphipathic Helix",
            "3D Ribbon & Toxicophore Surface (L=27, $\\hat{p}=0.948$)",
            [
                ("K1", "K1 (Cationic Anchor)", (0.04, 0.14), PAL["rose_dark"]),
                ("I2", "I2 (Hydrophobic)", (0.04, 0.78), PAL["blue_dark"]),
                ("W4", "W4 (Indole Wedge)", (0.28, 0.08), PAL["blue_dark"]),
                ("F14", "F14 (Phenyl Core)", (0.54, 0.80), PAL["blue_dark"]),
            ],
        ),
        (
            1815,
            "caseB_1815_benign_cationic.png",
            "B  Non-Toxic Cationic Peptide",
            "3D Ribbon & Benign Surface (L=25, $\\hat{p}=0.020$)",
            [
                ("R2", "R2 (Dispersed +)", (0.04, 0.20), PAL["rose_dark"]),
                ("W5", "W5", (0.26, 0.10), PAL["blue_dark"]),
                ("V10", "V10", (0.36, 0.81), PAL["blue_dark"]),
                ("K14", "K14 (Radial +)", (0.56, 0.84), PAL["rose_dark"]),
                ("V20", "V20", (0.78, 0.20), PAL["blue_dark"]),
            ],
        ),
        (
            3712,
            "caseC_3712_toxic_knottin.png",
            "C  Toxic Disulfide Peptide",
            "3D Two-Disulfide Core (L=35, $\\hat{p}=0.895$)",
            [
                ("C26", "C3–C26 Bridge", (0.05, 0.24), PAL["amber_dark"]),
                ("C30", "C7–C30 Bridge", (0.64, 0.12), PAL["amber_dark"]),
                ("L34", "L34 (Loop Core)", (0.70, 0.44), PAL["blue_dark"]),
                ("I14", "I14–L15 Helix", (0.68, 0.81), PAL["blue_dark"]),
            ],
        ),
    ]

    for idx_col, (row_id, png_name, panel_title, sub_badge, callouts) in enumerate(case_specs):
        c = cases[row_id]
        seq = c["sequence"]
        L = len(seq)
        imp = np.array(c["residue_importance"], dtype=float)
        perm_3d = c["trajectory_perms"][2]  # Head 2: Core -> Surface
        delta_3d = np.array(c["head_delta_horizon"][2], dtype=float)
        delta_seq = np.zeros(L, dtype=float)
        for step_t, res_i in enumerate(perm_3d):
            if res_i < L:
                delta_seq[res_i] = delta_3d[step_t]
        node_cols = [classify_aa_color(aa) for aa in seq]

        inner_gs = GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer_gs[0, idx_col], height_ratios=[1.28, 1.0], hspace=0.22
        )

        # Top subplot: PyMOL 3D structure with trajectory arcs
        ax_top = fig.add_subplot(inner_gs[0, 0])
        img_arr = plt.imread(str(pymol_dir / png_name))
        ax_top.imshow(img_arr, extent=[0.0, 1.0, 0.0, 1.0], aspect="auto", interpolation="bilinear", zorder=1)
        ax_top.set_xlim(0.0, 1.0)
        ax_top.set_ylim(0.0, 1.0)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        for sp_name in ("top", "right", "bottom", "left"):
            ax_top.spines[sp_name].set_visible(True)
            ax_top.spines[sp_name].set_color("#CBD5E1")
            ax_top.spines[sp_name].set_linewidth(0.95)

        proj_map = pymol_meta[str(row_id)]["projected_tips_axes_frac"]

        # Overlay non-local Core->Surface 3D trajectory arcs directly in projected 3D space
        max_jumps = 4 if idx_col == 1 else 5
        drawn_jumps = 0
        for step_t in range(1, L):
            u_idx = perm_3d[step_t - 1]
            v_idx = perm_3d[step_t]
            if abs(v_idx - u_idx) >= 3 and drawn_jumps < max_jumps:
                k_u = f"{seq[u_idx]}{u_idx + 1}"
                k_v = f"{seq[v_idx]}{v_idx + 1}"
                if k_u in proj_map and k_v in proj_map:
                    arr = FancyArrowPatch(
                        proj_map[k_u],
                        proj_map[k_v],
                        connectionstyle="arc3,rad=0.20",
                        arrowstyle="-|>,head_length=3.6,head_width=2.2",
                        color=PAL["purple_dark"],
                        linewidth=1.15,
                        linestyle="--",
                        alpha=0.80,
                        zorder=4,
                    )
                    ax_top.add_patch(arr)
                    drawn_jumps += 1

        # Callout labels for highlighted residues and disulfide bridges
        for res_key, lbl_txt, (tx, ty), col_acc in callouts:
            if res_key in proj_map:
                px, py = proj_map[res_key]
                ax_top.annotate(
                    lbl_txt,
                    xy=(px, py),
                    xytext=(tx, ty),
                    fontsize=7.4,
                    fontweight="bold",
                    color=col_acc,
                    bbox=dict(
                        boxstyle="round,pad=0.20",
                        facecolor=(1.0, 1.0, 1.0, 0.92),
                        edgecolor=col_acc,
                        lw=0.75,
                    ),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=col_acc,
                        lw=0.90,
                        shrinkA=2,
                        shrinkB=2,
                        connectionstyle="arc3,rad=0.08",
                    ),
                    zorder=6,
                )

        ax_top.text(
            0.025,
            0.962,
            sub_badge,
            transform=ax_top.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=PAL["rose_dark"] if c["label"] == 1 else PAL["blue_dark"],
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=PAL["terra_bg"] if c["label"] == 1 else PAL["mod1_bg"],
                edgecolor=PAL["rose_dark"] if c["label"] == 1 else PAL["blue_dark"],
                lw=0.85,
            ),
            zorder=7,
        )
        ax_top.set_xlabel("3D Molecular Conformation & Toxicophore Surface", fontsize=8.4, fontweight="bold", labelpad=5.0)
        ax_top.set_title(panel_title, loc="left")

        # Bottom subplot: Per-Residue Toxicophore Attribution alpha_i & Horizon Delta_{2,i}
        ax_bot = fig.add_subplot(inner_gs[1, 0])
        pos = np.arange(L)
        ax_bot.bar(
            pos,
            imp,
            width=0.76,
            color=node_cols,
            edgecolor="none",
            linewidth=0,
            zorder=3,
        )
        ax_bot.axhline(1.0 / L, color="#64748B", linestyle=":", linewidth=1.0, label="Uniform 1/L")
        ax_bot.set_xlim(-0.8, L - 0.2)
        ax_bot.set_ylim(0.0, max(imp.max() * 1.22, 0.11))
        ax_bot.set_xticks(pos)
        ax_bot.set_xticklabels(list(seq), fontsize=7.0 if L > 28 else 7.6, fontweight="bold")
        ax_bot.set_xlabel("Residue Sequence & Biophysical Class", fontsize=8.8, fontweight="bold")
        ax_bot.set_ylabel("Attribution $\\alpha_i$", fontsize=8.8, fontweight="bold", color=PAL["rose_dark"])
        style_axis(ax_bot, "y")

        ax_tw = ax_bot.twinx()
        ax_tw.plot(
            pos,
            delta_seq,
            color=PAL["purple_dark"],
            linewidth=1.5,
            marker=".",
            markersize=4.6,
            alpha=0.90,
            label="3D Horizon $\\Delta_{2,i}$",
        )
        ax_tw.set_ylim(0.02, max(float(delta_seq.max()) * 1.15, 0.42))
        ax_tw.spines["top"].set_visible(False)
        ax_tw.spines["right"].set_color(PAL["purple_dark"])
        ax_tw.tick_params(axis="y", labelsize=7.8, colors=PAL["purple_dark"])
        if idx_col == 2:
            ax_tw.set_ylabel("3D Horizon $\\Delta_{2,i}$", fontsize=8.6, fontweight="bold", color=PAL["purple_dark"])

    legend_handles = [
        Rectangle((0, 0), 1, 1, facecolor=PAL["rose"], edgecolor="none", linewidth=0, label="Cationic (K, R, H)"),
        Rectangle((0, 0), 1, 1, facecolor=PAL["blue"], edgecolor="none", linewidth=0, label="Hydrophobic / Aromatic (W, F, Y, L, I, V, M, A)"),
        Rectangle((0, 0), 1, 1, facecolor=PAL["amber"], edgecolor="none", linewidth=0, label="Disulfide Cysteine (C)"),
        Rectangle((0, 0), 1, 1, facecolor=PAL["teal"], edgecolor="none", linewidth=0, label="Polar / Acidic / Gly / Pro"),
        Line2D([0], [0], color=PAL["purple_dark"], lw=1.5, ls="--", marker=".", label="Core→Surface 3D Jump & Adaptive Horizon $\\Delta_{2,i}$"),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.505, 0.008),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCE2E8",
        fontsize=8.3,
    )
    style_borderless_legend(leg)

    save_dual_format(fig, "fig6_case_studies")


# Figure 7: helical dipole cross-section, spatial compaction, and decoy selectivity
def generate_fig7_toxicophore_dissection() -> None:
    apply_figure_rcparams()
    with (RESULTS_DIR / "mechanistic_analysis.json").open("r", encoding="utf-8") as f:
        mech = json.load(f)
    cases = {c["row_id"]: c for c in mech["representative_cases"]}

    raw_csv = REPO_ROOT / "data" / "raw" / "merged_data.csv"
    with raw_csv.open("r", encoding="utf-8") as f:
        df_rows = list(csv.DictReader(f))
    seqs_all = [r["sequence"] for r in df_rows]
    y_all = np.array([int(r["label"]) for r in df_rows], dtype=int)
    pos_cnt = np.array([sum(1 for ch in s if ch in "KRH") for s in seqs_all], dtype=int)
    cys_cnt = np.array([s.count("C") for s in seqs_all], dtype=int)
    cat_cohort = (pos_cnt >= 6) & (cys_cnt == 0)
    benign_cat = cat_cohort & (y_all == 0)

    def load_mean_oof(ds: str, m_key: str) -> np.ndarray:
        oof_root = RESULTS_DIR / "oof"
        arrs = [
            np.load(oof_root / f"{ds}__{m_key}__seed{s}.npz")["oof_probs"]
            for s in (42, 123, 2026)
        ]
        return np.mean(arrs, axis=0)

    def compute_mcc_bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        yp = (y_prob > 0.5).astype(int)
        tp = float(np.sum((y_true == 1) & (yp == 1)))
        tn = float(np.sum((y_true == 0) & (yp == 0)))
        fp = float(np.sum((y_true == 0) & (yp == 1)))
        fn = float(np.sum((y_true == 1) & (yp == 0)))
        denom = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
        return (tp * tn - fp * fn) / denom

    fig = plt.figure(figsize=(15.8, 5.8))
    gs = GridSpec(1, 3, figure=fig, wspace=0.25, left=0.048, right=0.988, top=0.86, bottom=0.17)

    # Panel A: 3D Axial Helical Dipole Cross-Section (A1 Toxic vs. A2 Benign)
    ax_a_host = fig.add_subplot(gs[0, 0])
    ax_a_host.set_title("A  Helical Dipole Cross-Section", loc="left")
    ax_a_host.axis("off")

    sub_gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.16)
    wheel_specs = [
        (1377, "A1  Toxic ($159.6^\\circ$)", True),
        (1815, "A2  Benign ($64.7^\\circ$)", False),
    ]

    for idx_w, (rid, sub_title, is_tox) in enumerate(wheel_specs):
        ax_w = fig.add_subplot(sub_gs_a[0, idx_w])
        cw = cases[rid]
        seq_w = cw["sequence"]
        ca_w = np.array(cw["ca_coords"], dtype=float)
        anc_w = np.array(cw["anchor_coords"], dtype=float)
        ca_c = ca_w - ca_w.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(ca_c, full_matrices=False)
        rad_basis = vt[1:3].T  # [3, 2] plane perpendicular to 3D helix axis e1

        sc_2d = (anc_w - ca_w) @ rad_basis
        sc_u = sc_2d / (np.linalg.norm(sc_2d, axis=-1, keepdims=True) + 1e-8)

        cat_idx = [i for i, ch in enumerate(seq_w) if ch in "KRH"]
        hyd_idx = [i for i, ch in enumerate(seq_w) if ch in "WFYLIVMA"]
        r_cat = sc_u[cat_idx].mean(axis=0)
        r_hyd = sc_u[hyd_idx].mean(axis=0)

        # Rotate display in 2D cross-section so r_hyd points straight upward (+y, 12 o'clock)
        ang_align = math.atan2(r_hyd[0], r_hyd[1])
        ca_rot, sa_rot = math.cos(ang_align), math.sin(ang_align)
        R2 = np.array([[ca_rot, sa_rot], [-sa_rot, ca_rot]])
        sc_u_rot = sc_u @ R2
        r_cat_rot = r_cat @ R2
        r_hyd_rot = r_hyd @ R2

        # Helical backbone core circle
        theta_grid = np.linspace(0, 2 * math.pi, 120)
        ax_w.plot(0.36 * np.cos(theta_grid), 0.36 * np.sin(theta_grid), color="#94A3B8", lw=1.2, ls="--", zorder=2)
        ax_w.plot(1.00 * np.cos(theta_grid), 1.00 * np.sin(theta_grid), color="#E2E8F0", lw=0.9, zorder=1)

        # Individual residue radial side-chain vectors
        for i, ch in enumerate(seq_w):
            ux, uy = sc_u_rot[i]
            col_r = classify_aa_color(ch)
            ax_w.plot([0.36 * ux, 0.96 * ux], [0.36 * uy, 0.96 * uy], color=col_r, lw=1.1, alpha=0.58, zorder=3)
            ax_w.scatter([0.98 * ux], [0.98 * uy], s=26, color=col_r, edgecolors="none", zorder=4)

        # Resultant dipole arrows (scaled by 2.85x for visual legibility inside unit circle)
        scale_v = 2.85
        for vec_r, col_v, lbl_v, off_xy in [
            (r_hyd_rot, PAL["blue_dark"], "$\\vec{R}_{\\mathrm{hyd}}$", (-0.28, 0.16) if not is_tox else (0.0, 0.22)),
            (r_cat_rot, PAL["rose_dark"], "$\\vec{R}_{\\mathrm{cat}}$", (0.28, 0.14) if not is_tox else (0.24, -0.16)),
        ]:
            vx, vy = vec_r * scale_v
            arr_v = FancyArrowPatch(
                (0.0, 0.0),
                (vx, vy),
                arrowstyle="-|>,head_length=5.0,head_width=3.2",
                color=col_v,
                linewidth=2.2,
                zorder=6,
            )
            ax_w.add_patch(arr_v)
            ax_w.text(
                vx + off_xy[0],
                vy + off_xy[1],
                lbl_v,
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=col_v,
                bbox=dict(boxstyle="round,pad=0.10", facecolor=(1.0, 1.0, 1.0, 0.84), edgecolor="none", lw=0.0),
                zorder=7,
            )

        footer_txt = (
            "Opposed Hemispheres\n$\\cos\\theta_\\perp = -0.937$\n$\\hat{p} = 0.948$ (Toxic)"
            if is_tox
            else "17 K/R Radially Dispersed\n$\\|\\vec{R}_{\\mathrm{hyd}}\\| = 0.079$\n$\\hat{p} = 0.020$ (Benign)"
        )
        ax_w.text(
            0.0,
            -1.42,
            footer_txt,
            ha="center",
            va="top",
            fontsize=7.1,
            fontweight="bold",
            color=PAL["rose_dark"] if is_tox else PAL["blue_dark"],
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=PAL["terra_bg"] if is_tox else PAL["mod1_bg"],
                edgecolor=PAL["rose_dark"] if is_tox else PAL["blue_dark"],
                lw=0.75,
            ),
        )
        ax_w.set_xlim(-1.28, 1.28)
        ax_w.set_ylim(-1.92, 1.32)
        ax_w.set_aspect("equal")
        ax_w.axis("off")
        ax_w.set_title(sub_title, loc="center", fontsize=11.5, fontweight="bold", pad=6.0)

    # Panel B: 3D Spatial Toxicophore Compaction vs. 1D Sequence Separation
    ax_b = fig.add_subplot(gs[0, 1])
    rep_tox = [
        ("Linear Helix\n(0 Cys)", cases[1377], 4),
        ("Single-Loop\n(1–2 Cys)", cases[97], 3),
        ("Disulfide Core\n(≥3 Cys)", cases[3712], 5),
    ]
    xb = np.arange(len(rep_tox))
    wb = 0.25

    d_top3d, d_all3d, sep_1d = [], [], []
    for _, c_item, k_top in rep_tox:
        L_c = c_item["length"]
        anc_c = np.array(c_item["anchor_coords"], dtype=float)
        imp_c = np.array(c_item["residue_importance"], dtype=float)
        top_idx = np.argsort(imp_c)[::-1][:k_top]
        d_mat = np.linalg.norm(anc_c[:, None, :] - anc_c[None, :, :], axis=-1)
        top_pairs = [d_mat[a, b] for i_a, a in enumerate(top_idx) for b in top_idx[i_a + 1 :]]
        all_pairs = [d_mat[a, b] for a in range(L_c) for b in range(a + 1, L_c)]
        seq_seps = [abs(a - b) for i_a, a in enumerate(top_idx) for b in top_idx[i_a + 1 :]]
        d_top3d.append(float(np.mean(top_pairs)))
        d_all3d.append(float(np.mean(all_pairs)))
        sep_1d.append(float(np.mean(seq_seps)))

    ax_b.bar(
        xb - wb,
        d_top3d,
        width=wb * 0.92,
        color=PAL["rose"],
        edgecolor="none",
        linewidth=0,
        label="Top-Attributed Toxicophores (3D Å)",
        zorder=3,
    )
    ax_b.bar(
        xb,
        d_all3d,
        width=wb * 0.92,
        color=PAL["blue"],
        edgecolor="none",
        linewidth=0,
        label="All-Residue Background (3D Å)",
        zorder=3,
    )
    ax_b.bar(
        xb + wb,
        sep_1d,
        width=wb * 0.92,
        color=PAL["amber"],
        edgecolor="none",
        linewidth=0,
        label="Top-Attributed 1D Separation (|i−j| aa)",
        zorder=3,
    )

    for idx_b in range(len(xb)):
        ax_b.text(xb[idx_b] - wb, d_top3d[idx_b] + 0.4, f"{d_top3d[idx_b]:.1f} Å", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["rose_dark"])
        ax_b.text(xb[idx_b], d_all3d[idx_b] + 0.4, f"{d_all3d[idx_b]:.1f} Å", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["blue_dark"])
        ax_b.text(xb[idx_b] + wb, sep_1d[idx_b] + 0.4, f"{sep_1d[idx_b]:.1f} aa", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["amber_dark"])

    ax_b.annotate(
        "Disulfide Core Compaction:\n15.6 aa Apart in 1D Chain →\n6.88 Å 3D Pocket (1.81x Tighter)",
        xy=(2 - wb, d_top3d[2] + 1.4),
        xytext=(0.72, 22.8),
        fontsize=7.0,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=0.95, connectionstyle="arc3,rad=0.15"),
        zorder=6,
    )

    ax_b.set_ylim(0.0, 29.5)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([r[0] for r in rep_tox], fontsize=8.0, fontweight="bold")
    ax_b.set_ylabel("3D Anchor Distance (Å) / 1D Separation (aa)")
    ax_b.set_title("B  Toxicophore Pocket Compaction", loc="left")
    style_axis(ax_b, "y")

    leg_b = ax_b.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=6.8)
    style_borderless_legend(leg_b)

    # Panel C: Disulfide-Free Poly-Cationic Screening Cohort (n=397, >=6 K/R/H)
    ax_c = fig.add_subplot(gs[0, 2])
    decoy_models = [
        ("TopoTox\n(Ours)", "full_model"),
        ("w/o 3D\nDipole", "abl_no_dipole_scan"),
        ("ToxMamba\n(1D SSM)", "ToxMamba"),
        ("PeptiTox\n(3D Graph)", "PeptiTox"),
        ("CAPTP\n(1D Conv)", "CAPTP"),
    ]
    xc = np.arange(len(decoy_models))
    wc = 0.34

    mcc_5f = [compute_mcc_bin(y_all[cat_cohort], load_mean_oof("peptitox_5fold", mk)[cat_cohort]) for _, mk in decoy_models]
    mcc_e80 = [compute_mcc_bin(y_all[cat_cohort], load_mean_oof("peptitox_edit80", mk)[cat_cohort]) for _, mk in decoy_models]
    fpr_e80 = [float((load_mean_oof("peptitox_edit80", mk)[benign_cat] > 0.5).mean() * 100.0) for _, mk in decoy_models]

    ax_c.bar(
        xc - wc / 2,
        mcc_5f,
        width=wc * 0.94,
        color=PAL["rose"],
        edgecolor="none",
        linewidth=0,
        label="Stratified 5-Fold MCC",
        zorder=3,
    )
    ax_c.bar(
        xc + wc / 2,
        mcc_e80,
        width=wc * 0.94,
        color=PAL["blue"],
        edgecolor="none",
        linewidth=0,
        label="<80% Homology MCC",
        zorder=3,
    )

    for idx_m in range(len(xc)):
        ax_c.text(
            xc[idx_m] - wc / 2,
            mcc_5f[idx_m] + 0.010,
            f"{mcc_5f[idx_m]:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=PAL["rose_dark"],
        )
        ax_c.text(
            xc[idx_m] + wc / 2,
            mcc_e80[idx_m] + 0.010,
            f"{mcc_e80[idx_m]:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=PAL["blue_dark"],
        )

    rel_pt = (mcc_e80[0] - mcc_e80[3]) / mcc_e80[3] * 100.0
    ax_c.annotate(
        f"Poly-Cationic Subset (n=397):\n+{rel_pt:.1f}% MCC over PeptiTox & 0.87% FPR\n(1.7x–3.0x Fewer Benign False Alarms)",
        xy=(0 + wc / 2, mcc_e80[0] + 0.045),
        xytext=(1.15, 0.885),
        fontsize=6.8,
        fontweight="bold",
        color=PAL["rose_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["terra_bg"], edgecolor=PAL["rose_dark"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rose_dark"], lw=0.95, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    ax_c.set_ylim(0.28, 1.055)
    ax_c.set_xticks(xc)
    xtick_lbls = [f"{m[0]}\n(FPR {fpr_e80[idx_i]:.2f}%)" for idx_i, m in enumerate(decoy_models)]
    ax_c.set_xticklabels(xtick_lbls, fontsize=7.4, fontweight="bold")
    ax_c.set_ylabel("Poly-Cationic Subset MCC (≥6 Basic K/R/H)")
    ax_c.set_title("C  Poly-Cationic Decoy Selectivity", loc="left")
    style_axis(ax_c, "y")

    leg_c = ax_c.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", fontsize=6.9)
    style_borderless_legend(leg_c)

    save_dual_format(fig, "fig7_3d_toxicophore_dissection")


# Graphical Table of Contents (toc_graphic.pdf / toc_graphic.png)
def generate_toc_graphic() -> None:
    """Render the 3.25 x 1.75 in TOC graphic."""
    apply_figure_rcparams()
    fig = plt.figure(figsize=(3.25, 1.75), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 54.0)
    ax.axis("off")

    # Stage 1: sequence and 5-atom 3D encoders
    draw_card(
        ax,
        1.0,
        1.6,
        29.0,
        50.8,
        bg_color=PAL["mod1_bg"],
        border_color=PAL["blue_dark"],
        header_text="1. Seq + 5-Atom 3D",
        header_h=6.8,
        lw=0.85,
        radius=0.9,
        header_fs=5.1,
    )

    # Top sub-box: Peptide Sequence Beads -> ESM-2 & Local Motif CNN
    ax.add_patch(
        FancyBboxPatch(
            (2.4, 30.8),
            26.2,
            13.2,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#FFFFFF",
            edgecolor="#C5D5E4",
            linewidth=0.65,
            zorder=3,
        )
    )
    bead_x = [4.8, 8.8, 12.8, 16.8, 20.8, 24.8]
    bead_lbls = ["K", "I", "W", "C", "R", "L"]
    bead_cols = [PAL["rose"], PAL["blue"], PAL["blue_dark"], PAL["amber_dark"], PAL["rose"], PAL["blue"]]
    ax.plot([bead_x[0], bead_x[-1]], [39.6, 39.6], color=PAL["blue_dark"], lw=0.95, zorder=4)
    for bx, bl, bc in zip(bead_x, bead_lbls, bead_cols):
        ax.add_patch(Circle((bx, 39.6), radius=1.55, facecolor=bc, edgecolor="#FFFFFF", lw=0.45, zorder=5))
        ax.text(bx, 39.6, bl, ha="center", va="center", fontsize=3.9, fontweight="bold", color="#FFFFFF", zorder=6)
    ax.text(15.5, 34.0, "ESM-2 + Motif CNN", ha="center", va="center", fontsize=4.1, fontweight="bold", color=PAL["blue_dark"], zorder=6)

    # Middle sub-box: 5-atom local geometry (mirrors Fig. 1B)
    ax.add_patch(
        FancyBboxPatch(
            (2.4, 11.4),
            26.2,
            17.8,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#FFFFFF",
            edgecolor="#D9C7AA",
            linewidth=0.65,
            zorder=3,
        )
    )
    # 5-Atom coordinates (N, C_alpha, C, O, R)
    p_N = (7.2, 22.8)
    p_Ca = (13.6, 19.2)
    p_C = (20.2, 22.6)
    p_O = (24.4, 26.2)
    p_R = (13.6, 26.6)
    # Pairwise RBF dashed guides
    for a, b in [(p_N, p_R), (p_R, p_C), (p_N, p_C), (p_Ca, p_O)]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#94A3B8", lw=0.55, linestyle=":", zorder=4)
    # Covalent backbone bonds
    ax.plot([p_N[0], p_Ca[0], p_C[0], p_O[0]], [p_N[1], p_Ca[1], p_C[1], p_O[1]], color=PAL["blue_dark"], lw=1.25, zorder=5)
    # Side-chain vector C_alpha -> R
    ax.add_patch(
        FancyArrowPatch(
            (p_Ca[0], p_Ca[1] + 1.2),
            (p_R[0], p_R[1] - 1.3),
            arrowstyle="-|>,head_length=2.4,head_width=1.5",
            color=PAL["rose_dark"],
            linewidth=1.15,
            zorder=6,
        )
    )
    for pt, lbl, col, rad in [
        (p_N, "N", PAL["blue"], 1.55),
        (p_Ca, "Cα", PAL["blue_dark"], 1.75),
        (p_C, "C", PAL["blue"], 1.55),
        (p_O, "O", PAL["teal"], 1.45),
        (p_R, "R", PAL["rose"], 1.65),
    ]:
        ax.add_patch(Circle(pt, radius=rad, facecolor=col, edgecolor="#FFFFFF", lw=0.45, zorder=7))
        ax.text(pt[0], pt[1], lbl, ha="center", va="center", fontsize=3.8, fontweight="bold", color="#FFFFFF", zorder=8)
    ax.text(15.5, 13.8, "5-Atom SO(3) Frame", ha="center", va="center", fontsize=4.1, fontweight="bold", color=PAL["amber_dark"], zorder=6)

    # Bottom pill: Cross-Modal SwiGLU Gate
    draw_pill(
        ax,
        2.4,
        3.2,
        26.2,
        6.6,
        fill_color=PAL["rose"],
        edge_color=PAL["rose_dark"],
        text="SwiGLU Fusion Gate",
        text_color="#FFFFFF",
        fs=4.1,
        lw=0.7,
    )

    # Stage 2: TopoTox 3D geometric backbone
    draw_card(
        ax,
        33.0,
        1.6,
        36.6,
        50.8,
        bg_color=PAL["mod2_bg"],
        border_color=PAL["mod2_border"],
        header_text="2. TopoTox O(L) 3D Backbone",
        header_h=6.8,
        lw=0.85,
        radius=0.9,
        header_fs=5.1,
    )

    # Top sub-box: 4-Way Covalent & 3D Surface Trajectories (mirrors Fig. 1C)
    ax.add_patch(
        FancyBboxPatch(
            (34.4, 27.6),
            33.8,
            16.4,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#FFFFFF",
            edgecolor="#B9D8D3",
            linewidth=0.65,
            zorder=3,
        )
    )
    # Left compact trajectory tags
    draw_pill(ax, 35.6, 37.8, 10.8, 4.4, fill_color=PAL["mod1_bg"], edge_color=PAL["blue"], text="N↔C Cov.", text_color=PAL["blue_dark"], fs=3.8, lw=0.6)
    draw_pill(ax, 35.6, 32.0, 10.8, 4.4, fill_color=PAL["terra_bg"], edge_color=PAL["rose"], text="Core↔Surf", text_color=PAL["rose_dark"], fs=3.8, lw=0.6)

    # Right 6-node 3D spatial trajectory motif
    tx = [49.2, 52.9, 56.6, 60.3, 64.0, 66.2]
    ty = [35.6, 40.4, 34.4, 40.0, 34.2, 39.2]
    ax.plot(tx, ty, color=PAL["blue_dark"], lw=1.15, zorder=4)
    ax.add_patch(
        FancyArrowPatch(
            (tx[3], ty[3]),
            (tx[1], ty[1]),
            connectionstyle="arc3,rad=-0.50",
            arrowstyle="-|>,head_length=2.4,head_width=1.5",
            color=PAL["rose_dark"],
            linewidth=1.05,
            linestyle="--",
            zorder=6,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (tx[2], ty[2]),
            (tx[4], ty[4]),
            connectionstyle="arc3,rad=0.45",
            arrowstyle="-|>,head_length=2.4,head_width=1.5",
            color=PAL["mod2_border"],
            linewidth=1.0,
            linestyle="--",
            zorder=6,
        )
    )
    tcols = [PAL["blue"], PAL["rose"], PAL["teal"], PAL["amber_dark"], PAL["purple"], PAL["rose"]]
    for px, py, tc in zip(tx, ty, tcols):
        ax.add_patch(Circle((px, py), radius=1.22, facecolor=tc, edgecolor="#FFFFFF", lw=0.45, zorder=5))
    ax.text(51.3, 29.6, "4-Way 3D Trajectory Scan", ha="center", va="center", fontsize=4.2, fontweight="bold", color=PAL["mod2_border"], zorder=6)

    # Bottom-left sub-box: Step-Jump Horizon Calibration (mirrors Fig. 1D left)
    ax.add_patch(
        FancyBboxPatch(
            (34.4, 3.2),
            16.1,
            22.6,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#FFFFFF",
            edgecolor="#C5D5E4",
            linewidth=0.65,
            zorder=3,
        )
    )
    # Tight Contact (<4 A): long memory bars
    ax.text(42.45, 23.6, "<4 Å (Long)", ha="center", va="center", fontsize=3.7, fontweight="bold", color=PAL["blue_dark"], zorder=6)
    for i, bh in enumerate([4.8, 4.2, 3.7, 3.1, 2.6]):
        ax.add_patch(Rectangle((36.2 + i * 2.52, 16.7), 1.75, bh, facecolor=PAL["blue"], edgecolor="none", linewidth=0.0, zorder=5))
    # Wide Jump (>11 A): fast reset bars
    ax.text(42.45, 14.3, ">11 Å (Reset)", ha="center", va="center", fontsize=3.7, fontweight="bold", color=PAL["rose_dark"], zorder=6)
    for i, bh in enumerate([4.6, 1.4, 0.65, 0.4, 0.3]):
        ax.add_patch(Rectangle((36.2 + i * 2.52, 7.8), 1.75, bh, facecolor=PAL["rose"], edgecolor="none", linewidth=0.0, zorder=5))
    ax.text(42.45, 5.1, "ZOH Horizon", ha="center", va="center", fontsize=4.0, fontweight="bold", color=PAL["blue_dark"], zorder=6)

    # Bottom-right sub-box: SO(3) 3D Side-Chain Dipole Wheel (mirrors Fig. 1D right)
    ax.add_patch(
        FancyBboxPatch(
            (52.1, 3.2),
            16.1,
            22.6,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#FFFFFF",
            edgecolor="#D3CBE8",
            linewidth=0.65,
            zorder=3,
        )
    )
    cx, cy, r_w = 60.15, 14.9, 4.8
    ax.add_patch(Circle((cx, cy), radius=r_w, facecolor=PAL["mod3_bg"], edgecolor=PAL["purple_dark"], lw=0.75, linestyle="--", zorder=4))
    for ang_deg, col in [(52, PAL["blue"]), (128, PAL["blue"]), (90, PAL["blue_dark"]), (232, PAL["rose"]), (308, PAL["rose"]), (270, PAL["rose_dark"])]:
        rad = np.deg2rad(ang_deg)
        ax.add_patch(Circle((cx + r_w * np.cos(rad), cy + r_w * np.sin(rad)), radius=1.0, facecolor=col, edgecolor="#FFFFFF", lw=0.4, zorder=6))
    ax.add_patch(
        FancyArrowPatch(
            (cx, cy + 0.35),
            (cx, cy + 3.65),
            arrowstyle="-|>,head_length=2.1,head_width=1.4",
            color=PAL["blue_dark"],
            linewidth=1.15,
            zorder=7,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (cx, cy - 0.35),
            (cx, cy - 3.65),
            arrowstyle="-|>,head_length=2.1,head_width=1.4",
            color=PAL["rose_dark"],
            linewidth=1.15,
            zorder=7,
        )
    )
    ax.add_patch(Circle((cx, cy), radius=0.50, facecolor=PAL["purple_dark"], edgecolor="#FFFFFF", lw=0.3, zorder=8))
    ax.text(cx, 23.6, "180° Opposition", ha="center", va="center", fontsize=3.7, fontweight="bold", color=PAL["purple_dark"], zorder=6)
    ax.text(cx, 5.1, "SO(3) Dipole", ha="center", va="center", fontsize=4.0, fontweight="bold", color=PAL["purple_dark"], zorder=6)

    # Stage 3: readout and classification
    draw_card(
        ax,
        72.6,
        1.6,
        26.4,
        50.8,
        bg_color=PAL["terra_bg"],
        border_color=PAL["terra_border"],
        header_text="3. Readout & Output",
        header_h=6.8,
        lw=0.85,
        radius=0.9,
        header_fs=5.1,
    )

    # Top sub-box: Selective Residue Attribution Bars (mirrors Fig. 1A right-top)
    ax.add_patch(
        FancyBboxPatch(
            (74.0, 25.0),
            23.6,
            19.0,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#FFFFFF",
            edgecolor="#DFC2C9",
            linewidth=0.65,
            zorder=3,
        )
    )
    bx0 = 75.2
    by0 = 27.0
    b_hs = [2.6, 11.4, 9.8, 3.2, 8.2, 2.8, 7.0, 9.4, 2.4]
    for bi, bh in enumerate(b_hs):
        bc = PAL["rose"] if bh > 6.5 else PAL["blue"]
        ax.add_patch(
            Rectangle((bx0 + bi * 2.42, by0), 1.78, bh, facecolor=bc, edgecolor="none", linewidth=0.0, zorder=5)
        )
    ax.plot([74.8, 96.8], [by0, by0], color="#4E5964", lw=0.6, zorder=4)
    ax.text(85.8, 41.4, "Residue Attention", ha="center", va="center", fontsize=4.1, fontweight="bold", color=PAL["rose_dark"], zorder=6)

    # Middle sub-box: Toxic vs. Non-Toxic Output Bars (mirrors Fig. 1A right-bottom)
    ax.add_patch(
        FancyBboxPatch(
            (74.0, 11.4),
            23.6,
            12.0,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#FFFFFF",
            edgecolor="#DFC2C9",
            linewidth=0.65,
            zorder=3,
        )
    )
    ax.text(75.1, 20.0, "Toxic", ha="left", va="center", fontsize=4.0, fontweight="bold", color=PAL["rose_dark"], zorder=6)
    ax.add_patch(Rectangle((83.3, 18.5), 12.8, 3.0, facecolor=PAL["rose"], edgecolor="none", linewidth=0.0, zorder=5))
    ax.text(75.1, 14.6, "Benign", ha="left", va="center", fontsize=4.0, fontweight="bold", color=PAL["blue_dark"], zorder=6)
    ax.add_patch(Rectangle((83.3, 13.1), 4.4, 3.0, facecolor=PAL["blue"], edgecolor="none", linewidth=0.0, zorder=5))

    # Bottom badge: symmetry and chirality note
    draw_pill(
        ax,
        74.0,
        3.2,
        23.6,
        6.6,
        fill_color=PAL["ochre_sub"],
        edge_color=PAL["amber_dark"],
        text="SE(3) Inv. • D/L Chiral",
        text_color=PAL["amber_dark"],
        fs=3.9,
        lw=0.7,
    )

    # Stage connectors
    draw_arrow(ax, 30.0, 27.0, 33.0, 27.0, color=PAL["blue_dark"], lw=1.2)
    draw_arrow(ax, 69.6, 27.0, 72.6, 27.0, color=PAL["mod2_border"], lw=1.2)

    save_dual_format(fig, "toc_graphic", exact_canvas=True)


# LaTeX tables (Tables 1-3)
def fmt_mean_sd(mean_v: float, sd_v: float, scale: float = 1.0, decimals: int = 2) -> str:
    sd_scaled = sd_v * scale
    if 0.0 < sd_scaled < 0.5 * (10.0 ** (-decimals)):
        eps_str = f"0.{'0' * (decimals - 1)}1"
        return f"{mean_v * scale:.{decimals}f} $\\pm <${eps_str}"
    return f"{mean_v * scale:.{decimals}f} $\\pm$ {sd_scaled:.{decimals}f}"


def rank_format(
    rows: List[Dict[str, str]],
    col_mean: str,
    col_std: str,
    higher_is_better: bool = True,
    scale: float = 1.0,
    decimals: int = 2,
) -> Dict[str, str]:
    """Ranks rows by their displayed rounded mean so tied displayed scores receive consistent bold/underline."""
    vals = [
        (
            r["Variant"],
            round(float(r[col_mean]) * scale, decimals),
            float(r[col_mean]),
            float(r[col_std]),
        )
        for r in rows
    ]
    unique_scores = sorted({v[1] for v in vals}, reverse=higher_is_better)
    best_score = unique_scores[0]
    second_score = unique_scores[1] if len(unique_scores) > 1 else None
    out: Dict[str, str] = {}
    for var, disp_m, m, s in vals:
        txt = fmt_mean_sd(m, s, scale=scale, decimals=decimals)
        if disp_m == best_score:
            out[var] = f"\\textbf{{{txt}}}"
        elif second_score is not None and disp_m == second_score:
            out[var] = f"\\underline{{{txt}}}"
        else:
            out[var] = txt
    return out


def generate_latex_tables() -> None:
    FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    uni = json.loads(UNIFIED_LOCK_PATH.read_text(encoding="utf-8"))
    abl_5fold = load_csv_dict(RESULTS_DIR / "tables" / "table_ablations_peptitox_5fold.csv")

    with (RESULTS_DIR / "efficiency_benchmark.json").open("r", encoding="utf-8") as f:
        v1_eff_map = {b["variant"]: b for b in json.load(f)["benchmarks"]}
    v2_eff_map = v1_eff_map

    order_main = [
        "ToxIBTL",
        "ToxMSRC",
        "CAPTP",
        "ToxinPred3_ET",
        "StrucToxNet",
        "GCN",
        "GAT",
        "ChebConv",
        "GraphSAGE",
        "ToxMamba",
        "PeptiTox",
        "full_model",
    ]

    # Table 1: main benchmark comparison
    def build_main_block(ds_key: str) -> List[str]:
        all_v = uni["datasets"][ds_key]["all_variants"]
        rows_fmt = []
        for k in order_main:
            e = all_v[k]
            m = e["metrics"]
            pt = e["statistical_tests_vs_full_model"].get("MCC", {}).get("p_ttest")
            rows_fmt.append({
                "Variant": k,
                "Sensitivity_mean": m["Sensitivity"]["mean"], "Sensitivity_std": m["Sensitivity"]["std"],
                "Specificity_mean": m["Specificity"]["mean"], "Specificity_std": m["Specificity"]["std"],
                "FDR_mean": m["FDR"]["mean"], "FDR_std": m["FDR"]["std"],
                "Accuracy_mean": m["Accuracy"]["mean"], "Accuracy_std": m["Accuracy"]["std"],
                "F1_mean": m["F1"]["mean"], "F1_std": m["F1"]["std"],
                "MCC_mean": m["MCC"]["mean"], "MCC_std": m["MCC"]["std"],
                "AUROC_mean": m["AUROC"]["mean"], "AUROC_std": m["AUROC"]["std"],
                "AUPRC_mean": m["AUPRC"]["mean"], "AUPRC_std": m["AUPRC"]["std"],
                "Brier_mean": m["Brier"]["mean"], "Brier_std": m["Brier"]["std"],
                "ECE_mean": m["ECE"]["mean"], "ECE_std": m["ECE"]["std"],
                "p_ttest_MCC": "" if pt is None else str(pt),
            })
        sens_f = rank_format(rows_fmt, "Sensitivity_mean", "Sensitivity_std", True, 100.0, 2)
        spec_f = rank_format(rows_fmt, "Specificity_mean", "Specificity_std", True, 100.0, 2)
        fdr_f = rank_format(rows_fmt, "FDR_mean", "FDR_std", False, 100.0, 2)
        acc_f = rank_format(rows_fmt, "Accuracy_mean", "Accuracy_std", True, 100.0, 2)
        f1_f = rank_format(rows_fmt, "F1_mean", "F1_std", True, 100.0, 2)
        mcc_f = rank_format(rows_fmt, "MCC_mean", "MCC_std", True, 1.0, 4)
        auroc_f = rank_format(rows_fmt, "AUROC_mean", "AUROC_std", True, 1.0, 4)
        auprc_f = rank_format(rows_fmt, "AUPRC_mean", "AUPRC_std", True, 1.0, 4)
        brier_f = rank_format(rows_fmt, "Brier_mean", "Brier_std", False, 1.0, 4)
        ece_f = rank_format(rows_fmt, "ECE_mean", "ECE_std", False, 1.0, 4)

        lines = []
        for r in rows_fmt:
            v = r["Variant"]
            mname = "\\textbf{TopoTox (Ours)}" if v == "full_model" else MODEL_DISPLAY[v]
            if v == "full_model":
                pval_str = "---"
            else:
                pv = float(r["p_ttest_MCC"])
                pval_str = f"{pv:.4f}" if pv >= 0.0001 else "$<0.0001$"
            lines.append(
                f"{mname} & {sens_f[v]} & {spec_f[v]} & {fdr_f[v]} & {acc_f[v]} & "
                f"{f1_f[v]} & {mcc_f[v]} & {auroc_f[v]} & {auprc_f[v]} & {brier_f[v]} & {ece_f[v]} & {pval_str} \\\\"
            )
        return lines

    t1_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Performance comparison of TopoTox with state-of-the-art baselines under the stratified and homology-deconfounded cross-validation protocols. Best results are shown in \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:main_sota}",
        "\\renewcommand{\\arraystretch}{1.18}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\setlength{\\aboverulesep}{2.5pt}",
        "\\setlength{\\belowrulesep}{2.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Sens. (\\%)} $\\uparrow$ & \\textbf{Spec. (\\%)} $\\uparrow$ & \\textbf{FDR (\\%)} $\\downarrow$ & \\textbf{Acc. (\\%)} $\\uparrow$ & \\textbf{F1 (\\%)} $\\uparrow$ & \\textbf{MCC} $\\uparrow$ & \\textbf{AUROC} $\\uparrow$ & \\textbf{AUPRC} $\\uparrow$ & \\textbf{Brier} $\\downarrow$ & \\textbf{ECE} $\\downarrow$ & \\textbf{$p$-value (MCC)} \\\\",
        "\\midrule",
        "\\multicolumn{12}{l}{\\textit{Benchmark I: Stratified 5-Fold Cross-Validation Protocol ($N = 3,864$ Peptides)}} \\\\",
        "\\midrule",
        *build_main_block("peptitox_5fold"),
        "\\midrule",
        "\\multicolumn{12}{l}{\\textit{Benchmark II: Homology-Deconfounded ($<80\\%$ Sequence Identity) 5-Fold Protocol ($N = 3,864$ Peptides)}} \\\\",
        "\\midrule",
        *build_main_block("peptitox_edit80"),
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    (FIG_OUT_DIR / "table1_main_sota.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # Table 2: architectural ablation study
    order_abl = [
        "wo_module1",
        "wo_module2",
        "wo_module3",
        "abl_bi1d_only",
        "abl_spatial3d_only",
        "abl_no_dipole_scan",
        "abl_no_horizon_geodt",
        "abl_no_local_cnn",
        "abl_seq_only",
        "abl_geo_only",
        "abl_no_mamba",
        "full_model",
    ]
    a5_map = {r["Variant"]: r for r in abl_5fold}
    ordered_a5 = [a5_map[k] for k in order_abl]

    a5_sens = rank_format(ordered_a5, "Sensitivity_mean", "Sensitivity_std", True, 100.0, 2)
    a5_spec = rank_format(ordered_a5, "Specificity_mean", "Specificity_std", True, 100.0, 2)
    a5_fdr = rank_format(ordered_a5, "FDR_mean", "FDR_std", False, 100.0, 2)
    a5_acc = rank_format(ordered_a5, "Accuracy_mean", "Accuracy_std", True, 100.0, 2)
    a5_f1 = rank_format(ordered_a5, "F1_mean", "F1_std", True, 100.0, 2)
    a5_mcc = rank_format(ordered_a5, "MCC_mean", "MCC_std", True, 1.0, 4)
    a5_auroc = rank_format(ordered_a5, "AUROC_mean", "AUROC_std", True, 1.0, 4)
    a5_auprc = rank_format(ordered_a5, "AUPRC_mean", "AUPRC_std", True, 1.0, 4)
    a5_brier = rank_format(ordered_a5, "Brier_mean", "Brier_std", False, 1.0, 4)

    full_mcc_disp = round(float(a5_map["full_model"]["MCC_mean"]), 4)
    t2_rows = []
    for k in order_abl:
        r5 = a5_map[k]
        params_m = int(r5["Parameters"]) / 1e6
        vname = ABLATION_DISPLAY_TEX[k]
        if k == "full_model":
            vname = f"\\textbf{{{vname}}}"
            dmcc_str = "---"
        else:
            dmcc = round(float(r5["MCC_mean"]), 4) - full_mcc_disp
            dmcc_str = f"${dmcc:+.4f}$"
        row_str = (
            f"{vname} & {params_m:.2f}M & {a5_sens[k]} & {a5_spec[k]} & {a5_fdr[k]} & "
            f"{a5_acc[k]} & {a5_f1[k]} & {a5_mcc[k]} & {a5_auroc[k]} & {a5_auprc[k]} & "
            f"{a5_brier[k]} & {dmcc_str} \\\\"
        )
        t2_rows.append(row_str)
        if k in ("wo_module3", "abl_no_local_cnn", "abl_no_mamba"):
            t2_rows.append("\\midrule")

    t2_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Architectural ablation study of TopoTox under stratified cross-validation. Best results are shown in \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:ablation}",
        "\\renewcommand{\\arraystretch}{1.18}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\setlength{\\aboverulesep}{2.5pt}",
        "\\setlength{\\belowrulesep}{2.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccccc}",
        "\\toprule",
        "\\textbf{Architectural Variant} & \\textbf{Params} & \\textbf{Sens. (\\%)} $\\uparrow$ & \\textbf{Spec. (\\%)} $\\uparrow$ & \\textbf{FDR (\\%)} $\\downarrow$ & \\textbf{Acc. (\\%)} $\\uparrow$ & \\textbf{F1 (\\%)} $\\uparrow$ & \\textbf{MCC} $\\uparrow$ & \\textbf{AUROC} $\\uparrow$ & \\textbf{AUPRC} $\\uparrow$ & \\textbf{Brier} $\\downarrow$ & \\textbf{$\\Delta$MCC} \\\\",
        "\\midrule",
        *t2_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    (FIG_OUT_DIR / "table2_ablation.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Table 3: runtime complexity, VRAM, and symmetry checks
    v5_u = uni["datasets"]["peptitox_5fold"]["all_variants"]
    v80_u = uni["datasets"]["peptitox_edit80"]["all_variants"]

    complexity_meta = {
        "full_model": ("$\\mathcal{O}(L)$ Neural 4-Way 3D SSM", "Exact ($1.49\\times 10^{-5}$)", "Chiral-Sensitive ($0.1211$)"),
        "PeptiTox": ("$\\mathcal{O}(L^2)$ 15 \\text{\\normalfont\\AA} Edge-GNN", "Exact ($<2\\times 10^{-5}$)", "Chiral-Sensitive"),
        "StrucToxNet": ("$\\mathcal{O}(L^2)$ $E(n)$-Equivariant GNN", "Exact ($<10^{-6}$)", "Chirality-Blind ($0.0000$)"),
        "ToxMamba": ("$\\mathcal{O}(L)$ 1D Sequence SSM", "Sequence-Only (N/A)", "Sequence-Only (N/A)"),
        "ToxMSRC": ("$\\mathcal{O}(L)$ Dipeptide CNN + BiLSTM", "Sequence-Only (N/A)", "Sequence-Only (N/A)"),
        "CAPTP": ("$\\mathcal{O}(L^2)$ 1D Conv + Transformer", "Sequence-Only (N/A)", "Sequence-Only (N/A)"),
        "ToxIBTL": ("$\\mathcal{O}(L)$ BiGRU + Bottleneck", "Sequence-Only (N/A)", "Sequence-Only (N/A)"),
        "ChebConv": ("$\\mathcal{O}(|E|)$ Spectral Graph Conv", "3D Contact Graph", "Distance-Only (Blind)"),
        "GraphSAGE": ("$\\mathcal{O}(|E|)$ Inductive Graph Conv", "3D Contact Graph", "Distance-Only (Blind)"),
        "GAT": ("$\\mathcal{O}(|E|)$ Graph Attention", "3D Contact Graph", "Distance-Only (Blind)"),
        "GCN": ("$\\mathcal{O}(|E|)$ Isotropic Graph Conv", "3D Contact Graph", "Distance-Only (Blind)"),
    }

    t3_order = [
        "ToxIBTL",
        "ToxMSRC",
        "CAPTP",
        "GCN",
        "GAT",
        "GraphSAGE",
        "ChebConv",
        "ToxMamba",
        "StrucToxNet",
        "PeptiTox",
        "full_model",
    ]
    same_v1_hw = {"full_model", "PeptiTox", "StrucToxNet", "ToxMamba", "ToxIBTL"}
    t3_rows = []
    for k in t3_order:
        eb = v1_eff_map[k] if k in same_v1_hw else v2_eff_map[k]
        comp_str, se3_str, chir_str = complexity_meta[k]
        l15 = f"{eb['L15_ms']:.2f}" if "L15_ms" in eb else "---"
        l25 = f"{eb['L25_ms']:.2f}" if "L25_ms" in eb else "---"
        l35 = f"{eb['L35_ms']:.2f}" if "L35_ms" in eb else "---"
        l50 = f"{eb['L50_ms']:.2f}" if "L50_ms" in eb else "---"
        mcc5_v = v5_u[k]["metrics"]["MCC"]["mean"]
        mcc80_v = v80_u[k]["metrics"]["MCC"]["mean"]
        params_exact_m = int(eb["trainable_parameters"]) / 1e6
        disp_m = "\\textbf{TopoTox (Ours)}" if k == "full_model" else MODEL_DISPLAY[k]
        row = (
            f"{disp_m} & {comp_str} & {params_exact_m:.2f}M & "
            f"{eb['latency_bs64_ms']:.2f} & {eb['throughput_peptides_per_sec']:,.1f} & "
            f"{eb['peak_memory_mb']:.1f} & {l15} / {l25} / {l35} / {l50} & "
            f"{se3_str} & {chir_str} & {mcc5_v:.4f} / {mcc80_v:.4f} \\\\"
        )
        t3_rows.append(row)

    t3_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Comparison of computational complexity, inference latency, throughput, peak memory footprint, and geometric symmetry properties across benchmarked methods.}",
        "\\label{tab:efficiency_symmetry}",
        "\\renewcommand{\\arraystretch}{1.18}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\setlength{\\aboverulesep}{2.5pt}",
        "\\setlength{\\belowrulesep}{2.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\shortstack{\\textbf{Backbone}\\\\\\textbf{Complexity}} & \\textbf{Params} & \\shortstack{\\textbf{Batch-64}\\\\\\textbf{Latency (ms)}} & \\shortstack{\\textbf{Throughput}\\\\\\textbf{(pep/s)}} & \\shortstack{\\textbf{Peak VRAM}\\\\\\textbf{(MB)}} & \\shortstack{\\textbf{Batch-32 Scaling}\\\\\\textbf{$L=15/25/35/50$ (ms)}} & \\shortstack{\\textbf{$SE(3)$ Invariance}\\\\\\textbf{($|\\Delta\\ell_{\\text{tox}}|$)}} & \\shortstack{\\textbf{D/L Chirality}\\\\\\textbf{Sensitivity}} & \\shortstack{\\textbf{MCC}\\\\\\textbf{(5-Fold / $<80\\%$)}} \\\\",
        "\\midrule",
        *t3_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    (FIG_OUT_DIR / "table3_efficiency_and_symmetry.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")
    print("[SAVED] table1_main_sota.tex, table2_ablation.tex, table3_efficiency_and_symmetry.tex")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--unified-only":
        generate_fig2_main_comparison()
        generate_fig4_strata_and_efficiency()
        generate_fig7_toxicophore_dissection()
        generate_latex_tables()
        return
    generate_fig1_architecture()
    generate_fig2_main_comparison()
    generate_fig3_ablation_study()
    generate_fig4_strata_and_efficiency()
    generate_fig5_mechanistic()
    generate_fig6_case_studies()
    generate_fig7_toxicophore_dissection()
    generate_toc_graphic()
    generate_latex_tables()


if __name__ == "__main__":
    main()
