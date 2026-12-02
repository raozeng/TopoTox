#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Fig. 8 (recipe controls, remote-homology, and external blind evaluation)
and Fig. 9 (ESMFold refolded in silico mutagenesis) for TopoTox.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_topotox_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

from plot_style import (
    FIGURE_PALETTE,
    apply_figure_rcparams,
    finalize_figure_style,
    style_borderless_legend,
)

PAL = FIGURE_PALETTE
UNIFIED_LOCK_PATH = REPO_ROOT / "results" / "locked_final_unified_facts.json"
LOCK_PATH = REPO_ROOT / "results" / "locked_supplement_facts.json"
PYMOL_PNG = REPO_ROOT / "results" / "pymol_sessions" / "caseC_3712_wt_vs_4cys_mut.png"
FIG_OUT_DIR = REPO_ROOT / "figures"
MS_FIG_DIR = REPO_ROOT / "figures"

C_BERRY = PAL["rose_dark"]      # #914153
C_ROSE = PAL["rose"]            # #BC6E80
C_NAVY = PAL["blue_dark"]      # #2E4D72
C_BLUE = PAL["blue"]           # #4E769E
C_TEAL_D = PAL["teal_dark"]  # #2D6B64
C_TEAL = PAL["teal"]         # #43877E
C_PURPLE_D = PAL["purple_dark"] # #5E468A
C_PURPLE = PAL["purple"]        # #7862A8
C_AMBER_D = PAL["amber_dark"]    # #9D6833
C_AMBER = PAL["amber"]    # #C28B4E
C_SLATE = "#6B7280"
C_LIGHT_SLATE = PAL["slate"]
C_GRID = "#E5E7EB"


def save_dual_format(fig: plt.Figure, stem: str) -> None:
    FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    MS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    finalize_figure_style(fig, max_sat=0.68)
    # Align subplot title sizing across full-width figures
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    main_axes = [ax for ax in fig.axes if ax.get_title(loc="left") and ax.get_title(loc="left")[0] in "ABC"]
    if main_axes:
        target_fs = 15.6
        for ax in main_axes:
            ax_w = ax.get_window_extent(renderer=renderer).width
            t_obj = ax._left_title
            t_obj.set_fontweight("bold")
            fs = target_fs
            while fs > 13.0:
                t_obj.set_fontsize(fs)
                if t_obj.get_window_extent(renderer=renderer).width <= ax_w * 1.03:
                    break
                fs -= 0.2
            target_fs = min(target_fs, fs)
        final_fs = round(target_fs, 1)
        for ax in main_axes:
            ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=final_fs, fontweight="bold", pad=11.0)
        print(f"  [TITLE_FS] {stem}: unified main subplot titles -> {final_fs} pt bold")
    pdf_path = FIG_OUT_DIR / f"{stem}.pdf"
    png_path = FIG_OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    if MS_FIG_DIR.resolve() != FIG_OUT_DIR.resolve():
        shutil.copy2(pdf_path, MS_FIG_DIR / f"{stem}.pdf")
        shutil.copy2(png_path, MS_FIG_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"[SAVED] {stem}.pdf, {stem}.png -> {FIG_OUT_DIR}")


def crop_and_pad_square(img_path: Path, target_aspect: float = 0.96, side_pad: int = 36) -> np.ndarray:
    """
    Crop margins around the 3D PyMOL render and pad vertically to match target_aspect = H / W.
    """
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im)
    non_white = np.any(arr < 248, axis=-1)
    ys, xs = np.where(non_white)
    if len(ys) == 0:
        return arr
    y0 = max(0, int(ys.min()) - side_pad)
    y1 = min(arr.shape[0], int(ys.max()) + side_pad)
    x0 = max(0, int(xs.min()) - side_pad)
    x1 = min(arr.shape[1], int(xs.max()) + side_pad)
    cropped = arr[y0:y1, x0:x1]
    h, w, _ = cropped.shape
    target_h = int(round(w * target_aspect))
    if target_h <= h:
        return cropped
    canvas = np.full((target_h, w, 3), 255, dtype=np.uint8)
    # Shift 3D render downward to leave room for top labels
    top_off = int(round((target_h - h) * 0.56))
    canvas[top_off : top_off + h, :, :] = cropped
    return canvas


def build_fig8_recipe_remote_external(uni: Dict) -> None:
    apply_figure_rcparams()
    fig = plt.figure(figsize=(15.6, 5.65), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.14, 1.12, 1.06], wspace=0.36)

    v5 = uni["datasets"]["peptitox_5fold"]["all_variants"]
    v80 = uni["datasets"]["peptitox_edit80"]["all_variants"]
    v50 = uni["datasets"]["peptitox_edit50"]["all_variants"]
    ext_tp3 = uni["external"]["toxinpred3_external"]["models"]
    ext_up = uni["external"]["uniprot_temporal"]["models"]

    # Panel A: Symmetric Recipe & Calibration Control (Stratified 5-Fold)
    axA = fig.add_subplot(gs[0, 0])
    items_a = [
        ("ToxMSRC", "ToxMSRC (BCE)", C_LIGHT_SLATE),
        ("CAPTP", "CAPTP (BCE)", C_LIGHT_SLATE),
        ("ToxinPred3_ET", "ToxinPred 3.0 ET", C_AMBER),
        ("PeptiTox_platt", "PeptiTox (+Platt)", C_SLATE),
        ("PeptiTox", "PeptiTox (BCE)", C_SLATE),
        ("GAT_platt", "GAT (+Platt)", C_BLUE),
        ("ToxMamba_platt", "ToxMamba (+Platt)", C_TEAL),
        ("topomamba_bce_platt", "TopoTox (BCE+Platt)", C_ROSE),
        ("full_model", "TopoTox (+R+P)", C_ROSE),
        ("topomamba_bce_only", "TopoTox (BCE)", C_BERRY),
    ]
    y_pos = np.arange(len(items_a))
    mccs = [v5[k]["metrics"]["MCC"]["mean"] for k, _, _ in items_a]
    stds = [v5[k]["metrics"]["MCC"]["std"] for k, _, _ in items_a]
    eces = [v5[k]["metrics"]["ECE"]["mean"] for k, _, _ in items_a]
    cols = [c for _, _, c in items_a]
    lbls = [l for _, l, _ in items_a]

    axA.barh(y_pos, mccs, height=0.64, color=cols, edgecolor="none", linewidth=0, zorder=3)
    axA.errorbar(mccs, y_pos, xerr=stds, fmt="none", ecolor="#2B2D42", elinewidth=1.0, capsize=2.2, zorder=4)
    for y_i, val, sd, ece, (k, _, _) in zip(y_pos, mccs, stds, eces, items_a):
        fw = "bold" if k in ("topomamba_bce_only", "full_model", "topomamba_bce_platt") else "normal"
        axA.text(val + sd + 0.0022, y_i, f"{val:.4f} (ECE {ece:.3f})", va="center", ha="left",
                 fontsize=7.3, fontweight=fw, color="#1F2937")

    axA.set_yticks(y_pos)
    axA.set_yticklabels(lbls, fontsize=8.1)
    for tick, (k, _, _) in zip(axA.get_yticklabels(), items_a):
        if k in ("topomamba_bce_only", "full_model", "topomamba_bce_platt"):
            tick.set_fontweight("bold")
            tick.set_color(C_BERRY)
    axA.set_xlim(0.745, 0.938)
    axA.set_xlabel("Stratified 5-Fold MCC (Mean ± SD & ECE)", fontsize=8.8, fontweight="bold")
    axA.set_title("A  Symmetric Recipe Control", loc="left", fontweight="bold", pad=11)
    axA.grid(axis="x", linestyle="--", alpha=0.45, color=C_GRID, zorder=0)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # Panel B: Homology-Stress Degradation Trajectory (5-Fold -> <80% -> <50% ID)
    axB = fig.add_subplot(gs[0, 1])
    x_reg = np.array([0, 1, 2])
    reg_labels = ["Stratified\n5-Fold", "Homology\n<80% ID", "Remote\n<50% ID"]

    def get_traj(vid: str) -> list:
        return [
            v5[vid]["metrics"]["MCC"]["mean"],
            v80[vid]["metrics"]["MCC"]["mean"],
            v50[vid]["metrics"]["MCC"]["mean"],
        ]

    series_b = [
        ("topomamba_bce_only", "TopoTox (BCE)", C_BERRY, "o", "-", 2.5, 6.8),
        ("full_model", "TopoTox (+R+P)", C_ROSE, "s", "--", 1.8, 5.4),
        ("ChebConv", "ChebConv", C_BLUE, "^", "-.", 1.6, 5.2),
        ("GraphSAGE", "GraphSAGE", C_TEAL, "v", ":", 1.6, 5.2),
        ("ToxMamba", "ToxMamba", C_PURPLE, "P", ":", 1.5, 5.0),
        ("PeptiTox", "PeptiTox", C_NAVY, "X", ":", 1.5, 5.0),
        ("ToxinPred3_ET", "ToxinPred 3.0 ET", C_AMBER, "D", "-.", 1.8, 5.2),
        ("CAPTP", "CAPTP", "#6B7280", "h", "--", 1.5, 4.8),
        ("ToxMSRC", "ToxMSRC", C_LIGHT_SLATE, "d", "-", 1.6, 4.8),
    ]

    for vid, name, col, mk, ls, lw, ms in series_b:
        vals = get_traj(vid)
        z = 6 if vid == "topomamba_bce_only" else (5 if vid in ("full_model", "ToxinPred3_ET", "ToxMSRC") else 4)
        axB.plot(x_reg, vals, marker=mk, linestyle=ls, linewidth=lw, markersize=ms,
                 color=col, label=name, zorder=z)

    # Callout annotations
    axB.annotate("TopoTox (BCE): 0.761 (#1)\n+0.014 vs GAT (p=0.033);\n#1 AUROC 0.939 & ECE 0.056",
                 xy=(2.0, v50["topomamba_bce_only"]["metrics"]["MCC"]["mean"]), xytext=(1.12, 0.862),
                 fontsize=7.0, fontweight="bold", color=C_BERRY,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAF3F5", edgecolor="none"),
                 arrowprops=dict(arrowstyle="->", color=C_BERRY, lw=1.1, connectionstyle="arc3,rad=-0.10"))
    axB.annotate("Non-PLM collapse at <50% ID:\nCAPTP 0.707 | ToxMSRC 0.668\nTP3 ET 0-Cys recall only 0.6%",
                 xy=(2.0, v50["ToxMSRC"]["metrics"]["MCC"]["mean"]), xytext=(0.04, 0.628),
                 fontsize=6.6, fontweight="bold", color=C_AMBER_D,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor="#FAF5EA", edgecolor="none"),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER_D, lw=1.0, connectionstyle="arc3,rad=0.10"))

    axB.set_xticks(x_reg)
    axB.set_xticklabels(reg_labels, fontsize=8.5, fontweight="bold")
    axB.set_xlim(-0.15, 2.34)
    axB.set_ylim(0.618, 0.918)
    axB.set_ylabel("5-Fold Cross-Validation MCC", fontsize=9.0, fontweight="bold")
    axB.set_title("B  Homology-Stress Trajectory", loc="left", fontweight="bold", pad=11)
    axB.grid(axis="y", linestyle="--", alpha=0.45, color=C_GRID, zorder=0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    legB = axB.legend(loc="lower left", bbox_to_anchor=(0.0, 0.165), fontsize=6.0, frameon=True,
                      ncol=2, columnspacing=0.48, handlelength=1.35, labelspacing=0.24, borderpad=0.28)
    style_borderless_legend(legB)

    # Panel C: Dual Independent External & Temporal Blind Cohorts
    axC = fig.add_subplot(gs[0, 2])
    models_c = [
        ("topomamba_bce_only", "TopoTox (BCE)"),
        ("PeptiTox", "PeptiTox"),
        ("ToxMamba", "ToxMamba"),
        ("GAT", "GAT"),
        ("ToxinPred3_ET", "ToxinPred 3.0 ET"),
        ("CAPTP", "CAPTP"),
        ("ToxMSRC", "ToxMSRC"),
    ]
    x_c = np.arange(len(models_c))
    w = 0.24

    up_auc = [ext_up[k]["strata"]["All"]["seed_mean"]["AUROC"] for k, _ in models_c]
    up_lt40 = [ext_up[k]["strata"]["lt40_ID"]["seed_mean"]["AUROC"] for k, _ in models_c]
    up_c3_mcc = [ext_up[k]["strata"]["C3plus"]["seed_mean"]["MCC"] for k, _ in models_c]

    axC.bar(x_c - w, up_auc, width=w, color=C_NAVY, edgecolor="none", linewidth=0,
            label="UniProt Temporal AUROC (n=303)", zorder=3)
    axC.bar(x_c, up_lt40, width=w, color=C_TEAL, edgecolor="none", linewidth=0,
            label="Temporal <40% ID AUROC (n=146)", zorder=3)
    axC.bar(x_c + w, up_c3_mcc, width=w, color=C_BERRY, edgecolor="none", linewidth=0,
            label="Temporal ≥3-Cys MCC (n=93)", zorder=3)

    axC.text(0 - w, up_auc[0] + 0.012, f"{up_auc[0]:.3f}", ha="center", va="bottom",
             fontsize=6.1, fontweight="bold", color=C_NAVY, zorder=6)
    axC.text(0 + 0.045, up_lt40[0] + 0.013, f"{up_lt40[0]:.3f}", ha="center", va="bottom",
             fontsize=6.1, fontweight="bold", color=C_TEAL_D, zorder=6,
             bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
    axC.text(0 + w + 0.095, up_c3_mcc[0] + 0.013, f"{up_c3_mcc[0]:.3f}", ha="center", va="bottom",
             fontsize=6.1, fontweight="bold", color=C_BERRY, zorder=6)
    axC.text(0.0, 0.945, "#1 on all 3 temporal metrics", ha="left", va="center",
             fontsize=6.7, fontweight="bold", color=C_BERRY,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAF3F5", edgecolor="none"))

    axC.set_xticks(x_c)
    axC.set_xticklabels([l for _, l in models_c], fontsize=7.6, rotation=28, ha="right")
    axC.get_xticklabels()[0].set_fontweight("bold")
    axC.get_xticklabels()[0].set_color(C_BERRY)
    axC.set_ylim(0.20, 1.075)
    axC.set_ylabel("Temporal Blind Metric Score", fontsize=9.0, fontweight="bold")
    axC.set_title("C  Temporal Blind Evaluation", loc="left", fontweight="bold", pad=11)
    axC.grid(axis="y", linestyle="--", alpha=0.45, color=C_GRID, zorder=0)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    legC = axC.legend(loc="upper right", fontsize=6.9, frameon=True)
    style_borderless_legend(legC)

    save_dual_format(fig, "fig8_recipe_remote_external")


def build_fig9_refolded_mutagenesis(supp: Dict) -> None:
    apply_figure_rcparams()
    fig = plt.figure(figsize=(15.6, 5.65), dpi=300)
    # Spacer column between Panel B and Panel C
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.05, 0.98, 0.24, 1.08], wspace=0.16)

    mut = supp["mutagenesis"]
    fs_all = mut["faithfulness_summary"]["all"]
    fs_dis = mut["faithfulness_summary"]["disulfide_C3plus"]

    # Panel A: Cohort-wide refolded alanine deletion
    axA = fig.add_subplot(gs[0, 0])
    ks = np.array([1, 2, 3, 4])
    top_m = [fs_all[f"k={k}"]["top_mean_drop"] for k in ks]
    top_se = [fs_all[f"k={k}"]["top_std_drop"] / np.sqrt(30.0) for k in ks]
    bot_m = [fs_all[f"k={k}"]["bottom_mean_drop"] for k in ks]
    rnd_m = [fs_all[f"k={k}"]["random_mean_drop"] for k in ks]

    axA.plot(ks, top_m, marker="o", linewidth=2.4, markersize=6.8, color=C_BERRY, label="Top-k attributed → Ala (± SEM)", zorder=5)
    axA.fill_between(ks, np.array(top_m) - np.array(top_se), np.array(top_m) + np.array(top_se),
                     color=C_ROSE, alpha=0.20, linewidth=0, zorder=2)
    axA.plot(ks, rnd_m, marker="s", linestyle="--", linewidth=1.8, markersize=5.6, color=C_NAVY, label="Random-k → Ala", zorder=4)
    axA.plot(ks, bot_m, marker="^", linestyle=":", linewidth=1.9, markersize=5.8, color=C_TEAL, label="Bottom-k attributed → Ala", zorder=4)
    axA.plot([], [], marker="d", linestyle="-.", linewidth=1.3, markersize=4.4, color=C_AMBER, label="Top-k non-Cys → Ala (inset)")

    # Significance callouts to the right of inset
    axA.annotate("p = 0.0019\n(vs Bottom)", xy=(3.0, top_m[2]), xytext=(2.78, 0.166),
                 fontsize=7.2, fontweight="bold", color=C_BERRY, zorder=8,
                 arrowprops=dict(arrowstyle="->", color=C_BERRY, lw=1.0))
    axA.annotate("p = 0.0073\n(vs Bottom)", xy=(4.0, top_m[3]), xytext=(3.18, 0.218),
                 fontsize=7.2, fontweight="bold", color=C_BERRY, zorder=8,
                 arrowprops=dict(arrowstyle="->", color=C_BERRY, lw=1.0))

    # Upper-left inset for disulfide-rich subset
    ax_in = axA.inset_axes([0.16, 0.56, 0.33, 0.33])
    ax_in.set_facecolor("#FFFFFF")
    ax_in.set_zorder(6)
    d_top = [fs_dis[f"k={k}"]["top_mean_drop"] for k in ks]
    d_bot = [fs_dis[f"k={k}"]["bottom_mean_drop"] for k in ks]
    d_rnd = [fs_dis[f"k={k}"]["random_mean_drop"] for k in ks]
    d_nc = [fs_dis[f"k={k}"]["top_noncys_mean_drop"] for k in ks]
    ax_in.plot(ks, d_top, marker="o", lw=1.8, ms=4.0, color=C_BERRY)
    ax_in.plot(ks, d_rnd, marker="s", lw=1.2, ms=3.2, ls="--", color=C_NAVY)
    ax_in.plot(ks, d_bot, marker="^", lw=1.2, ms=3.2, ls=":", color=C_TEAL)
    ax_in.plot(ks, d_nc, marker="d", lw=1.1, ms=3.0, ls="-.", color=C_AMBER)
    ax_in.set_title("Disulfide-Rich (n=15)\nk=4: p=0.0075 / 0.028", fontsize=6.4, fontweight="bold", pad=2.5)
    ax_in.set_xticks(ks)
    ax_in.set_yticks([0.00, 0.04, 0.08])
    ax_in.tick_params(labelsize=6.4, pad=2.0)
    ax_in.set_ylim(-0.005, 0.095)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.grid(axis="y", ls="--", alpha=0.35, color=C_GRID)

    axA.set_xticks(ks)
    axA.set_xticklabels([f"k = {k}" for k in ks], fontsize=8.8, fontweight="bold")
    axA.set_xlim(0.8, 4.25)
    axA.set_ylim(-0.005, 0.252)
    axA.set_ylabel("Mean Re-Folded Drop Δp̂ (WT − Mut)", fontsize=8.8, fontweight="bold")
    axA.set_xlabel("Substituted Residues (Re-Folded via ESM2 + ESMFold)", fontsize=8.4, fontweight="bold")
    axA.set_title("A  Deletion Faithfulness (n=30)", loc="left", fontweight="bold", pad=11)
    axA.grid(axis="y", linestyle="--", alpha=0.45, color=C_GRID, zorder=0)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    legA = axA.legend(loc="lower right", fontsize=6.6, frameon=True, labelspacing=0.26, borderpad=0.30)
    style_borderless_legend(legA)

    # Panel B: PyMOL 3D superposition
    axB = fig.add_subplot(gs[0, 1])
    img_arr = crop_and_pad_square(PYMOL_PNG, target_aspect=1.42, side_pad=36)
    axB.imshow(img_arr)
    axB.set_xticks([])
    axB.set_yticks([])
    for sp in axB.spines.values():
        sp.set_visible(False)

    axB.text(0.01, 0.98, "Wild-Type 2-SS Core\nC3–C26 & C7–C30 intact\np̂ = 0.897 (Toxic)",
             transform=axB.transAxes, va="top", ha="left", fontsize=7.2, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F8FC", edgecolor="none"))
    axB.text(0.99, 0.98, "4-Cys→Ala Mutant\nRe-folded via ESMFold\np̂ = 0.478 (Non-Toxic)",
             transform=axB.transAxes, va="top", ha="right", fontsize=7.2, fontweight="bold", color=C_BERRY,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FAF3F5", edgecolor="none"))
    axB.text(0.50, 0.02, "Fold Collapse: Cα RMSD = 10.85 Å | Δp̂ = +0.419",
             transform=axB.transAxes, va="bottom", ha="center", fontsize=7.2, fontweight="bold", color="#1F2937",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F3F4F6", edgecolor="none"))
    axB.set_title("B  3D Disulfide Fold Collapse", loc="left", fontweight="bold", pad=10)

    # Panel C: Structure-guided mutagenesis controls
    axC = fig.add_subplot(gs[0, 3])
    wb_map = {w["case_id"]: w for w in mut["walkthroughs"]}
    c_muts = {m["mutation"]: m for m in wb_map["Case_C_row3712_TwoDisulfide_Venom"]["mutants"]}
    a_muts = {m["mutation"]: m for m in wb_map["Case_A_row1377_Linear_Helix"]["mutants"]}

    rows_c = [
        ("A: Q19S+H23S+G25S (Ctrl)", a_muts["Q19S+H23S+G25S"]["delta_prob"], C_LIGHT_SLATE, "dip 178°"),
        ("A: I2S+W4S+M8S+F14S (+8)", a_muts["I2S+W4S+M8S+F14S"]["delta_prob"], C_AMBER, "dip 174°→131°"),
        ("C: I14S+L34S (Non-Cys)", c_muts["I14S+L34S"]["delta_prob"], C_SLATE, "RMSD 6.2 Å"),
        ("C: K9A+K12A+K16A (Ctrl)", c_muts["K9A+K12A+K16A"]["delta_prob"], C_TEAL, "RMSD 6.7 Å"),
        ("C: C7A+C30A (1 Bridge)", c_muts["C7A+C30A"]["delta_prob"], C_BLUE, "RMSD 1.5 Å"),
        ("C: C3A+C26A (1 Bridge)", c_muts["C3A+C26A"]["delta_prob"], C_NAVY, "RMSD 5.6 Å"),
        ("C: 4-Cys→Ala (2 Bridges)", c_muts["C3A+C7A+C26A+C30A"]["delta_prob"], C_BERRY, "RMSD 10.9 Å; Flipped"),
    ]
    yc = np.arange(len(rows_c))
    vals_c = [r[1] for r in rows_c]
    cols_c = [r[2] for r in rows_c]
    lbls_c = [r[0] for r in rows_c]

    axC.barh(yc, vals_c, height=0.62, color=cols_c, edgecolor="none", linewidth=0, zorder=3)
    axC.axvline(0.0, color="#374151", linewidth=0.9, zorder=4)
    axC.axhline(1.5, color="#D1D5DB", linestyle="--", linewidth=0.9, zorder=2)

    for yi, (lbl, val, col, note) in enumerate(rows_c):
        x_t = max(val, 0.0) + 0.012
        fw = "bold" if yi in (1, 5, 6) else "normal"
        tc = C_BERRY if yi == 6 else (C_AMBER_D if yi == 1 else "#1F2937")
        axC.text(x_t, yi, f"{val:+.3f} ({note})", va="center", ha="left", fontsize=7.2, fontweight=fw, color=tc)

    axC.set_yticks(yc)
    axC.set_yticklabels(lbls_c, fontsize=7.8)
    for idx_b in (1, 6):
        axC.get_yticklabels()[idx_b].set_fontweight("bold")
    axC.set_xlim(-0.06, 0.68)
    axC.set_xlabel("Toxicity Probability Reduction Δp̂ = p̂(WT) − p̂(Mutant)", fontsize=8.6, fontweight="bold")
    axC.set_title("C  Targeted Case Mutagenesis", loc="left", fontweight="bold", pad=11)
    axC.grid(axis="x", linestyle="--", alpha=0.45, color=C_GRID, zorder=0)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    save_dual_format(fig, "fig9_refolded_mutagenesis")


def main() -> None:
    uni = json.loads(UNIFIED_LOCK_PATH.read_text(encoding="utf-8"))
    build_fig8_recipe_remote_external(uni)
    if "--fig8-only" not in sys.argv:
        supp = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        build_fig9_refolded_mutagenesis(supp)
    print("[DONE] Generated Fig. 8 and Fig. 9.")


if __name__ == "__main__":
    main()
