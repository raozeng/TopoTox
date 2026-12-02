#!/usr/bin/env python3
"""
Shared Matplotlib color palette and figure styling utilities for TopoTox.

Provides the figure palette (`FIGURE_PALETTE`), custom colormaps
(`REF_CONTACT_CMAP`, `REF_ROSE_CMAP`, `REF_PURPLE_CMAP`, `REF_BLUE_CMAP`),
and formatting helpers (`apply_figure_rcparams`, `style_borderless_legend`,
`finalize_figure_style`). Also supports a CLI check mode:
    python3 scripts/plot_style.py --fig-dir figures --script scripts/generate_all_figures.py
"""

import argparse
import ast
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_topotox_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, hsv_to_rgb, rgb_to_hsv, to_rgba
from matplotlib.container import BarContainer
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

# Manuscript figure palette
FIGURE_PALETTE: Dict[str, str] = {
    "rose": "#BC6E80",        # primary accent
    "rose_dark": "#914153",   # dark primary accent
    "rose_light": "#F2E2E6",  # light primary tint
    "blue": "#4E769E",       # steel blue
    "blue_dark": "#2E4D72",  # dark navy
    "blue_light": "#DFECF3", # light blue tint
    "teal": "#43877E",     # teal
    "teal_dark": "#2D6B64",# dark teal
    "purple": "#7862A8",      # purple
    "purple_dark": "#5E468A", # dark purple
    "cerulean": "#5186A8",    # cerulean
    "amber": "#C28B4E", # amber
    "amber_dark": "#9D6833",   # dark amber
    "sage": "#76A89D",    # sage
    "slate": "#9AA6B5",   # slate
    "mod1_bg": "#F4F8FC",
    "mod1_sub": "#DFECF3",
    "mod1_border": "#2E4D72",
    "mod2_bg": "#F2FAF8",
    "mod2_sub": "#D6ECE8",
    "mod2_border": "#2D6B64",
    "mod3_bg": "#F6F4FC",
    "mod3_sub": "#E5E0F5",
    "mod3_border": "#5E468A",
    "ochre_bg": "#FAF5EA",
    "ochre_sub": "#F4EBD7",
    "ochre_border": "#9D6833",
    "terra_bg": "#FAF3F5",
    "terra_border": "#914153",
    "slate_dark": "#2B3542",
    "slate_mid": "#526071",
    "slate_light": "#E8EEF4",
}

REF_CONTACT_CMAP = LinearSegmentedColormap.from_list(
    "ref_contact_teal_navy",
    ["#F5F9EE", "#DBE9D8", "#8BBCC3", "#5186A8", "#2E4D72"],
    N=256,
)

REF_ROSE_CMAP = LinearSegmentedColormap.from_list(
    "ref_berry_rose",
    ["#FDF7F8", "#F2DFE4", "#DDAAB7", "#BC6E80", "#914153"],
    N=256,
)

REF_PURPLE_CMAP = LinearSegmentedColormap.from_list(
    "ref_royal_purple",
    ["#F7F5FC", "#E3DDF3", "#B1A3D4", "#7862A8", "#5E468A"],
    N=256,
)

REF_BLUE_CMAP = LinearSegmentedColormap.from_list(
    "ref_oxford_blue",
    ["#F4F8FC", "#DCE8F4", "#9BB8D4", "#5B7C9B", "#2E4D72"],
    N=256,
)

# Backwards-compatible aliases
HEAT_CMAP = REF_ROSE_CMAP
COOL_CMAP = REF_CONTACT_CMAP

BANNED_VIVID_CMAPS = (
    "YlOrBr",
    "Oranges",
    "YlOrRd",
    "OrRd",
    "Reds",
    "jet",
    "hot",
    "turbo",
    "tab10",
)


def apply_figure_rcparams() -> None:
    """Configure default Matplotlib typography and spacing."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#2B3542",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.8,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.32,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    })


def clamp_rgba_saturation(color, max_sat: float = 0.68, sat_scale: float = 0.90):
    """Clamp HSV saturation to at most max_sat."""
    if color is None or (isinstance(color, str) and color.lower() == "none"):
        return color
    try:
        r, g, b, a = to_rgba(color)
    except Exception:
        return color
    if a == 0.0:
        return (r, g, b, a)
    h, s, v = rgb_to_hsv(np.array([r, g, b], dtype=float))
    if s > max_sat:
        s = min(s * sat_scale, max_sat)
    rgb = hsv_to_rgb(np.array([h, np.clip(s, 0.0, max_sat), np.clip(v, 0.0, 1.0)]))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(a))


def style_borderless_legend(leg, max_sat: float = 0.68) -> None:
    """Removes borders from all Rectangle handles inside a Matplotlib Legend."""
    if leg is None:
        return
    handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
    for handle in handles:
        if isinstance(handle, Rectangle):
            handle.set_edgecolor("none")
            handle.set_linewidth(0.0)
            handle.set_facecolor(clamp_rgba_saturation(handle.get_facecolor(), max_sat=max_sat))


def finalize_figure_style(fig: plt.Figure, max_sat: float = 0.68) -> None:
    """Remove bar/legend strokes and clamp saturation across a figure."""
    bar_rects = set()
    for ax in fig.axes:
        for container in ax.containers:
            if isinstance(container, BarContainer):
                for patch in container.patches:
                    patch.set_edgecolor("none")
                    patch.set_linewidth(0.0)
                    bar_rects.add(patch)

        for p in ax.patches:
            fc = p.get_facecolor()
            if fc is not None and len(fc) == 4 and fc[3] > 0.0:
                p.set_facecolor(clamp_rgba_saturation(fc, max_sat=max_sat))
            if p not in bar_rects:
                ec = p.get_edgecolor()
                if ec is not None and len(ec) == 4 and ec[3] > 0.0:
                    p.set_edgecolor(clamp_rgba_saturation(ec, max_sat=max_sat))

        for ln in ax.lines:
            ln.set_color(clamp_rgba_saturation(ln.get_color(), max_sat=max_sat))

        for col in ax.collections:
            fcs = col.get_facecolor()
            if fcs is not None and len(fcs) > 0:
                col.set_facecolor([clamp_rgba_saturation(c, max_sat=max_sat) for c in fcs])
            ecs = col.get_edgecolor()
            if ecs is not None and len(ecs) > 0:
                col.set_edgecolor([clamp_rgba_saturation(c, max_sat=max_sat) for c in ecs])

        for img in ax.images:
            cmap = img.get_cmap()
            lut = cmap(np.linspace(0.0, 1.0, 256))
            lut_clamped = np.array([clamp_rgba_saturation(c, max_sat=max_sat) for c in lut])
            img.set_cmap(LinearSegmentedColormap.from_list(f"{cmap.name}_ref", lut_clamped, N=256))

        for txt in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if txt is not None:
                txt.set_color(clamp_rgba_saturation(txt.get_color(), max_sat=max_sat))
                bb = txt.get_bbox_patch()
                if bb is not None:
                    fc_b = bb.get_facecolor()
                    if fc_b is not None and len(fc_b) == 4 and fc_b[3] > 0.0:
                        bb.set_facecolor(clamp_rgba_saturation(fc_b, max_sat=max_sat))
                    ec_b = bb.get_edgecolor()
                    if ec_b is not None and len(ec_b) == 4 and ec_b[3] > 0.0:
                        bb.set_edgecolor(clamp_rgba_saturation(ec_b, max_sat=max_sat))

    all_legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    for leg in all_legends:
        style_borderless_legend(leg, max_sat=max_sat)

    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        groups: Dict[str, List[plt.Axes]] = {}
        for ax in fig.axes:
            t_str = ax.get_title(loc="left") or ax.get_title(loc="center")
            if not t_str or not t_str.strip():
                continue
            s = t_str.strip()
            if re.match(r"^A[1-4]\s+", s):
                groups.setdefault("subgrid", []).append(ax)
            elif re.match(r"^[A-F]\s+", s):
                groups.setdefault("main", []).append(ax)
        fig_w = float(fig.get_size_inches()[0])
        for gname, ax_list in groups.items():
            max_cap = 13.2 if gname == "subgrid" else min(15.2, 14.8 * (fig_w / 15.6))
            min_floor = 11.5
            group_best_fs = max_cap
            for ax in ax_list:
                ax_bbox = ax.get_window_extent(renderer=renderer)
                if ax_bbox.width <= 30:
                    continue
                t_obj = ax._left_title if ax.get_title(loc="left") else ax.title
                t_obj.set_fontweight("bold")
                lo, hi, best_fs = min_floor, max_cap, min_floor
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    t_obj.set_fontsize(mid)
                    t_bbox = t_obj.get_window_extent(renderer=renderer)
                    if t_bbox.width <= ax_bbox.width * 0.982:
                        best_fs = mid
                        lo = mid
                    else:
                        hi = mid
                group_best_fs = min(group_best_fs, best_fs)
            final_fs = round(group_best_fs, 1)
            for ax in ax_list:
                loc = "left" if ax.get_title(loc="left") else "center"
                t_str = ax.get_title(loc=loc)
                pad_val = 7.5 if gname == "subgrid" else (10.5 if final_fs >= 13.0 else 9.5)
                ax.set_title(t_str, loc=loc, fontsize=final_fs, fontweight="bold", pad=pad_val)
    except Exception:
        pass


def audit_figures(
    fig_dir: Path,
    script_paths: List[Path],
    min_p95: float = 0.34,
    max_p99: float = 0.72,
) -> Tuple[bool, List[str]]:
    """Check figure scripts and rendered PNGs for consistent styling."""
    errors: List[str] = []
    notes: List[str] = []

    for sp in script_paths:
        if not sp.exists():
            continue
        src = sp.read_text(encoding="utf-8", errors="ignore")
        cmap_pat = r"cmap\s*=\s*['\"](?:" + "|".join(BANNED_VIVID_CMAPS) + r")['\"]"
        found_cmaps = re.findall(cmap_pat, src)
        if found_cmaps:
            errors.append(f"{sp.name}: uses banned neon colormap(s): {sorted(set(found_cmaps))}")
        else:
            notes.append(f"[PASS] {sp.name}: zero banned neon colormaps")

        try:
            tree = ast.parse(src, filename=str(sp))
            bad_bars: List[str] = []
            total_bars = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"bar", "barh"}:
                    total_bars += 1
                    kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                    ec_node = kw_map.get("edgecolor") or kw_map.get("ec")
                    if ec_node is None:
                        if "finalize_figure_style" not in src:
                            bad_bars.append(f"L{node.lineno}:{node.func.attr}(missing edgecolor='none')")
                    elif isinstance(ec_node, ast.Constant) and str(ec_node.value).lower() != "none":
                        bad_bars.append(f"L{node.lineno}:{node.func.attr}(edgecolor={ec_node.value!r})")
            if bad_bars:
                errors.append(f"{sp.name}: bordered bar call(s) detected: {bad_bars}")
            elif total_bars > 0:
                notes.append(f"[PASS] {sp.name}: all {total_bars} bar/barh call(s) AST-verified borderless")
        except SyntaxError as exc:
            errors.append(f"{sp.name}: syntax error during AST bar audit: {exc}")

    pngs = sorted(fig_dir.glob("*.png"))
    if not pngs:
        errors.append(f"No PNG figures found in {fig_dir}")
        return False, errors

    for pf in pngs:
        img = mpimg.imread(pf)[..., :3]
        hsv = mcolors.rgb_to_hsv(img)
        sat = hsv[..., 1]
        val = hsv[..., 2]
        chrom = sat[(sat > 0.05) & (val > 0.15) & (val < 0.98)]
        mean_s = float(chrom.mean()) if len(chrom) else 0.0
        p95_s = float(np.percentile(chrom, 95)) if len(chrom) else 0.0
        p99_s = float(np.percentile(chrom, 99)) if len(chrom) else 0.0
        max_s = float(chrom.max()) if len(chrom) else 0.0
        ok_fig = (p95_s >= min_p95) and (p99_s <= max_p99)
        tag = "[PASS]" if ok_fig else "[FAIL]"
        notes.append(f"{tag} {pf.name:42s} | mean_S={mean_s:.3f} | p95_S={p95_s:.3f} | p99_S={p99_s:.3f} | max_S={max_s:.3f}")
        if p95_s < min_p95:
            errors.append(f"{pf.name} has low color saturation (p95_S={p95_s:.3f} < {min_p95})")
        if p99_s > max_p99:
            errors.append(f"{pf.name} exceeds saturation bound (p99_S={p99_s:.3f} > {max_p99})")

    return len(errors) == 0, (notes + [f"[ERROR] {e}" for e in errors])


def main() -> None:
    parser = argparse.ArgumentParser(description="Check figure scripts and rendered PNGs for consistent Matplotlib styling.")
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    parser.add_argument("--script", type=Path, action="append", default=[])
    parser.add_argument("--min-p95", type=float, default=0.34)
    parser.add_argument("--max-p99", type=float, default=0.72)
    args = parser.parse_args()

    scripts = args.script or [Path("scripts/generate_all_figures.py")]
    ok, lines = audit_figures(args.fig_dir, scripts, min_p95=args.min_p95, max_p99=args.max_p99)
    print("Figure style check")
    for ln in lines:
        print(" ", ln)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
