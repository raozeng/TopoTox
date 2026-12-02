# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
#     "numpy",
#     "pillow",
# ]
# ///
"""
Headless PyMOL 3D renderer for representative peptide conformations.

Reconstructs all-heavy-atom peptide structures anchored to ESMFold C_alpha and
side-chain anchor coordinates, encodes TopoTox per-residue attribution weights in
the B-factor column, saves PDB and PyMOL session files, and exports cropped PNGs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import numpy as np
from PIL import Image
import pymol  # pytype: disable=import-error

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # pytype: disable=import-error

AA1_TO_AA3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, eps)


def kabsch_so3(P: np.ndarray, Q: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted Kabsch rotation R in SO(3) (det=+1) minimizing sum w_k ||P_k R^T - Q_k||^2."""
    H = (P * weights[:, None]).T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    return Vt.T @ D @ U.T


def build_residue_templates() -> Dict[str, List[Tuple[str, str, np.ndarray]]]:
    """Extract canonical L-amino acid heavy-atom coordinates centered at CA from PyMOL `fab`."""
    templates: Dict[str, List[Tuple[str, str, np.ndarray]]] = {}
    for aa1 in AA1_TO_AA3:
        obj = f"tmpl_{aa1}"
        cmd.fab(f"A{aa1}A", obj, ss=1)
        model = cmd.get_model(f"{obj} and resi 2 and not hydro")
        ca_coord = None
        atoms_raw = []
        for at in model.atom:
            if at.name == "OXT":
                continue
            xyz = np.array(at.coord, dtype=float)
            if at.name == "CA":
                ca_coord = xyz
            atoms_raw.append((at.name, at.symbol, xyz))
        cmd.delete(obj)
        assert ca_coord is not None
        templates[aa1] = [(nm, sym, xyz - ca_coord) for nm, sym, xyz in atoms_raw]
    return templates


def reconstruct_all_atom_pdb(
    seq: str,
    ca_coords: np.ndarray,
    anchor_coords: np.ndarray,
    bfactors: np.ndarray,
    templates: Dict[str, List[Tuple[str, str, np.ndarray]]],
    pdb_path: Path,
) -> List[Tuple[int, int]]:
    """
    Reconstruct full heavy-atom PDB anchored on `ca_coords`
    and aligned to `anchor_coords - ca_coords` outward side-chain vectors with trans-peptide planes.
    Detects tertiary disulfide pairs using ESMFold side-chain anchor proximity (`d_anc < 5.2 A`).
    """
    L = len(seq)
    tangents = np.zeros((L, 3), dtype=float)
    s_dirs = np.zeros((L, 3), dtype=float)
    for i in range(L):
        if i == 0:
            tangents[i] = unit(ca_coords[1] - ca_coords[0])
        elif i == L - 1:
            tangents[i] = unit(ca_coords[L - 1] - ca_coords[L - 2])
        else:
            tangents[i] = unit(ca_coords[i + 1] - ca_coords[i - 1])
        sc_v = anchor_coords[i] - ca_coords[i]
        if np.linalg.norm(sc_v) > 0.25:
            s_dirs[i] = unit(sc_v)
        else:
            prev_v = ca_coords[max(i - 1, 0)] - ca_coords[i]
            next_v = ca_coords[min(i + 1, L - 1)] - ca_coords[i]
            b = prev_v + next_v
            s_dirs[i] = unit(-b) if np.linalg.norm(b) > 1e-4 else np.array([0.0, 1.0, 0.0])

    res_atoms: List[Dict[str, Tuple[str, np.ndarray]]] = []
    for i, aa1 in enumerate(seq):
        tmpl = templates[aa1]
        t_map = {nm: xyz for nm, _, xyz in tmpl}
        t_tangent = unit(t_map["C"] - t_map["N"])
        sc_pts = [xyz for nm, _, xyz in tmpl if nm not in ("N", "CA", "C", "O")]
        t_sc = unit(np.mean(sc_pts, axis=0)) if sc_pts else unit(-(t_map["N"] + t_map["C"]))
        t_ortho = unit(np.cross(t_tangent, t_sc))

        q_tangent = tangents[i]
        q_sc = s_dirs[i]
        cross_qs = np.cross(q_tangent, q_sc)
        q_ortho = unit(cross_qs) if np.linalg.norm(cross_qs) > 1e-5 else np.array([0.0, 0.0, 1.0])

        P = np.vstack([t_tangent, t_sc, t_ortho])
        Q = np.vstack([q_tangent, q_sc, q_ortho])
        R = kabsch_so3(P, Q, np.array([1.2, 2.5, 0.5]))

        atom_dict: Dict[str, Tuple[str, np.ndarray]] = {}
        for nm, sym, rel_xyz in tmpl:
            atom_dict[nm] = (sym, ca_coords[i] + R @ rel_xyz)
        res_atoms.append(atom_dict)

    for i in range(L - 1):
        ca_i = ca_coords[i]
        ca_next = ca_coords[i + 1]
        u_axis = unit(ca_next - ca_i)
        if i + 2 < L:
            curl = np.cross(ca_next - ca_i, ca_coords[i + 2] - ca_next)
        elif i > 0:
            curl = np.cross(ca_i - ca_coords[i - 1], ca_next - ca_i)
        else:
            curl = np.cross(u_axis, s_dirs[i])
        in_plane = unit(np.cross(curl, u_axis)) if np.linalg.norm(curl) > 1e-4 else unit(s_dirs[i] - np.dot(s_dirs[i], u_axis) * u_axis)
        co_hint = unit(tangents[i] + 0.35 * in_plane)
        co_perp = co_hint - np.dot(co_hint, u_axis) * u_axis
        p_vec = unit(co_perp) if np.linalg.norm(co_perp) > 1e-5 else in_plane

        c_pos = ca_i + 0.38 * (ca_next - ca_i) + 0.42 * p_vec
        n_next_pos = ca_i + 0.65 * (ca_next - ca_i) - 0.36 * p_vec
        bis = unit((ca_i - c_pos) + (n_next_pos - c_pos))
        o_pos = c_pos - 1.23 * bis

        res_atoms[i]["C"] = ("C", c_pos)
        res_atoms[i]["O"] = ("O", o_pos)
        res_atoms[i + 1]["N"] = ("N", n_next_pos)

    # Detect disulfide bridges via ESMFold side-chain anchor proximity (prioritizing non-local |ia-ib| >= 5)
    cys_indices = [i for i, ch in enumerate(seq) if ch == "C" and "SG" in res_atoms[i] and "CB" in res_atoms[i]]
    ss_pairs: List[Tuple[int, int]] = []
    used_cys = set()
    cand_pairs = []
    for idx_a, ia in enumerate(cys_indices):
        for ib in cys_indices[idx_a + 1 :]:
            if abs(ia - ib) >= 3:
                d_anc = float(np.linalg.norm(anchor_coords[ia] - anchor_coords[ib]))
                # Prioritize tertiary cross-strand/cross-helix bridges over local i,i+4 proximity
                priority = 0 if abs(ia - ib) >= 5 else 1
                cand_pairs.append((priority, d_anc, ia, ib))
    cand_pairs.sort()
    for _, d_anc, ia, ib in cand_pairs:
        if ia not in used_cys and ib not in used_cys and d_anc < 5.2:
            cb_a = res_atoms[ia]["CB"][1]
            cb_b = res_atoms[ib]["CB"][1]
            mid = 0.5 * (cb_a + cb_b)
            dir_ab = unit(cb_b - cb_a)
            res_atoms[ia]["SG"] = ("S", mid - 1.03 * dir_ab)
            res_atoms[ib]["SG"] = ("S", mid + 1.03 * dir_ab)
            ss_pairs.append((min(ia, ib) + 1, max(ia, ib) + 1))
            used_cys.add(ia)
            used_cys.add(ib)

    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    serial = 1
    for i, aa1 in enumerate(seq):
        aa3 = AA1_TO_AA3[aa1]
        bf = float(bfactors[i])
        ordered_names = [nm for nm, _, _ in templates[aa1] if nm in res_atoms[i]]
        for nm in ordered_names:
            sym, xyz = res_atoms[i][nm]
            nm_fmt = f" {nm:<3s}" if len(nm) < 4 else f"{nm:<4s}"
            lines.append(
                f"ATOM  {serial:5d} {nm_fmt} {aa3:>3s} A{i+1:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{bf:6.2f}          {sym:>2s}"
            )
            serial += 1
    lines.append("TER")
    for r1, r2 in ss_pairs:
        lines.append(f"SSBOND   1 CYS A {r1:4d}    CYS A {r2:4d}")
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ss_pairs


def project_3d_to_pixel(xyz: np.ndarray, view: Tuple[float, ...], width: int, height: int) -> Tuple[float, float]:
    """Project 3D model coordinate `xyz` into 2D image pixel `(px, py)` (top-left origin) using PyMOL `get_view()`."""
    # PyMOL get_view() rotation matrix maps model to camera via v_cam = M.T @ (xyz - origin) + cam_pos
    M = np.array(view[0:9], dtype=float).reshape(3, 3)
    origin = np.array(view[12:15], dtype=float)
    cam_pos = np.array(view[9:12], dtype=float)
    fov = float(cmd.get_setting_float("field_of_view"))
    orthoscopic = str(cmd.get("orthoscopic")).strip().lower() in ("1", "on", "true")
    v_cam = M.T @ (xyz - origin) + cam_pos

    aspect = float(width) / float(height)
    if orthoscopic or abs(v_cam[2]) < 1e-6:
        half_h = -cam_pos[2] * math.tan(math.radians(fov * 0.5))
    else:
        half_h = -v_cam[2] * math.tan(math.radians(fov * 0.5))
    half_w = half_h * aspect

    nx = v_cam[0] / max(half_w, 1e-6)
    ny = v_cam[1] / max(half_h, 1e-6)
    px = (nx * 0.5 + 0.5) * width
    py = (0.5 - ny * 0.5) * height
    return float(px), float(py)


def register_academic_palette() -> None:
    """Register figure palette colors in PyMOL."""
    cmd.set_color("acad_navy", [0x2E / 255.0, 0x4D / 255.0, 0x72 / 255.0])
    cmd.set_color("acad_steel", [0x58 / 255.0, 0x7E / 255.0, 0xA3 / 255.0])
    cmd.set_color("acad_ice", [0xC9 / 255.0, 0xD9 / 255.0, 0xE8 / 255.0])
    cmd.set_color("acad_blush", [0xE6 / 255.0, 0xBE / 255.0, 0xC8 / 255.0])
    cmd.set_color("acad_rose", [0xBC / 255.0, 0x6E / 255.0, 0x80 / 255.0])
    cmd.set_color("acad_burgundy", [0x91 / 255.0, 0x41 / 255.0, 0x53 / 255.0])
    cmd.set_color("acad_amber", [0xC2 / 255.0, 0x8B / 255.0, 0x4E / 255.0])


def render_single_case(
    case_dict: dict,
    key_residues_1idx: List[int],
    templates: Dict[str, List[Tuple[str, str, np.ndarray]]],
    out_dir: Path,
    tag: str,
    force_helix_ranges: List[Tuple[int, int]] | None = None,
    extra_turns: List[Tuple[str, float]] | None = None,
) -> Dict[str, Any]:
    seq = case_dict["sequence"]
    L = len(seq)
    ca = np.array(case_dict["ca_coords"], dtype=float)
    anc = np.array(case_dict["anchor_coords"], dtype=float)
    imp = np.array(case_dict["residue_importance"], dtype=float)
    enrich = imp * float(L)

    pdb_path = out_dir / f"{tag}.pdb"
    pse_path = out_dir / f"{tag}.pse"
    raw_png = out_dir / f"{tag}_raw.png"
    crop_png = out_dir / f"{tag}.png"

    ss_pairs = reconstruct_all_atom_pdb(seq, ca, anc, enrich, templates, pdb_path)
    assert pdb_path.is_file(), f"Missing PDB file: {pdb_path}"

    cmd.reinitialize()
    register_academic_palette()
    cmd.bg_color("white")
    cmd.set("orthoscopic", 1)
    cmd.load(str(pdb_path), "pep")
    n_atoms = cmd.count_atoms("pep")
    if n_atoms == 0:
        raise RuntimeError(f"0 atoms loaded for {tag}")

    cmd.dss("pep")
    if force_helix_ranges:
        for r_start, r_end in force_helix_ranges:
            cmd.alter(f"pep and resi {r_start}-{r_end}", "ss='H'")
        cmd.rebuild("pep")

    cmd.hide("everything", "all")
    cmd.show("cartoon", "pep")
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_oval_length", 1.18)
    cmd.set("cartoon_oval_width", 0.28)
    cmd.set("cartoon_loop_radius", 0.22)

    for i in range(L):
        r_idx = i + 1
        e_val = enrich[i]
        if e_val >= 1.85:
            col = "acad_burgundy"
        elif e_val >= 1.30:
            col = "acad_rose"
        elif e_val >= 1.03:
            col = "acad_blush"
        else:
            col = "acad_steel"
        cmd.color(col, f"pep and resi {r_idx}")

    cmd.show("surface", "pep")
    cmd.set("transparency", 0.68, "pep")
    cmd.set("surface_quality", 1)
    cmd.set("two_sided_lighting", 1)
    cmd.set("ambient", 0.44)
    cmd.set("direct", 0.60)
    cmd.set("specular", 0.16)
    cmd.set("shininess", 18.0)
    cmd.set("depth_cue", 0)

    if key_residues_1idx:
        resi_expr = "+".join(str(r) for r in key_residues_1idx)
        cmd.select("key_res", f"pep and resi {resi_expr} and not name C+O+N")
        cmd.show("sticks", "key_res")
        cmd.set("stick_radius", 0.21, "key_res")
        for r in key_residues_1idx:
            aa = seq[r - 1]
            if aa in ("K", "R", "H"):
                cmd.color("acad_burgundy" if enrich[r - 1] >= 1.35 else "acad_rose", f"pep and resi {r} and not name C+O+N+CA")
            elif aa == "C":
                cmd.color("acad_amber", f"pep and resi {r} and not name C+O+N+CA")
            else:
                cmd.color("acad_navy", f"pep and resi {r} and not name C+O+N+CA")

    for r1, r2 in ss_pairs:
        cmd.bond(f"pep and resi {r1} and name SG", f"pep and resi {r2} and name SG")
        cmd.select(f"ss_{r1}_{r2}", f"pep and resi {r1}+{r2} and (name CA+CB+SG)")
        cmd.show("sticks", f"ss_{r1}_{r2}")
        cmd.set("stick_radius", 0.24, f"ss_{r1}_{r2}")
        cmd.color("acad_amber", f"pep and resi {r1}+{r2} and name CB+SG")

    cmd.orient("pep")
    if extra_turns:
        for ax_name, deg in extra_turns:
            cmd.turn(ax_name, deg)
    cmd.zoom("pep", buffer=1.2)
    cmd.set("ray_opaque_background", 1)

    W, H = 1800, 1200
    cmd.png(str(raw_png), width=W, height=H, dpi=300)
    cmd.save(str(pse_path))
    view = cmd.get_view()

    # Collect 3D centroids of sidechain tips for each residue and project to pixel space
    res_tip_3d: Dict[int, np.ndarray] = {}
    for r in range(1, L + 1):
        m_sc = cmd.get_model(f"pep and resi {r} and not name N+CA+C+O")
        if m_sc.atom:
            pts = np.array([at.coord for at in m_sc.atom], dtype=float)
            # Pick outermost side-chain atom relative to CA
            m_ca = cmd.get_model(f"pep and resi {r} and name CA")
            ca_pt = np.array(m_ca.atom[0].coord, dtype=float)
            dists = np.linalg.norm(pts - ca_pt, axis=-1)
            res_tip_3d[r] = pts[int(np.argmax(dists))]
        else:
            m_ca = cmd.get_model(f"pep and resi {r} and name CA")
            res_tip_3d[r] = np.array(m_ca.atom[0].coord, dtype=float)

    # Auto-crop margins while maintaining ~1.48:1 aspect ratio
    im = Image.open(raw_png).convert("RGB")
    arr = np.array(im)
    non_white = np.any(arr < 250, axis=-1)
    ys, xs = np.where(non_white)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    target_aspect = 1.45
    pad_x = int(bw * 0.14)
    pad_y = int(bh * 0.22)  # vertical margin for labels
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1) - bh * 0.03
    cw = bw + 2 * pad_x
    ch = bh + 2 * pad_y
    if cw / ch < target_aspect:
        cw = int(ch * target_aspect)
    else:
        ch = int(cw / target_aspect)

    left = max(0, int(round(cx - 0.5 * cw)))
    top = max(0, int(round(cy - 0.5 * ch)))
    right = min(W, left + cw)
    bottom = min(H, top + ch)
    cropped = im.crop((left, top, right, bottom))
    cropped.save(crop_png)
    raw_png.unlink(missing_ok=True)

    cW, cH = cropped.size
    proj_norm: Dict[str, Tuple[float, float]] = {}
    for r, pt3 in res_tip_3d.items():
        px, py = project_3d_to_pixel(pt3, view, W, H)
        ux = (px - left) / float(cW)
        uy = 1.0 - (py - top) / float(cH)  # Matplotlib axes fraction (bottom-left origin)
        proj_norm[f"{seq[r-1]}{r}"] = (round(ux, 4), round(uy, 4))

    print(f"[PYMOL OK] {tag}: size={cW}x{cH}, ss_pairs={ss_pairs}")
    return {
        "tag": tag,
        "crop_size": [cW, cH],
        "ss_pairs": ss_pairs,
        "projected_tips_axes_frac": proj_norm,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    mech_path = repo_root / "results" / "metrics" / "mechanistic_analysis.json"
    out_dir = repo_root / "results" / "pymol_sessions"
    out_dir.mkdir(parents=True, exist_ok=True)

    with mech_path.open("r", encoding="utf-8") as f:
        cases = {c["row_id"]: c for c in json.load(f)["representative_cases"]}

    templates = build_residue_templates()

    def detect_helical_spans(ca_arr: np.ndarray) -> List[Tuple[int, int]]:
        L_n = len(ca_arr)
        is_h = np.zeros(L_n, dtype=bool)
        for i in range(L_n - 4):
            d3 = float(np.linalg.norm(ca_arr[i + 3] - ca_arr[i]))
            d4 = float(np.linalg.norm(ca_arr[i + 4] - ca_arr[i]))
            if 4.4 <= d3 <= 6.2 and 5.0 <= d4 <= 7.2:
                is_h[i : i + 5] = True
        spans = []
        i = 0
        while i < L_n:
            if is_h[i]:
                j = i
                while j + 1 < L_n and is_h[j + 1]:
                    j += 1
                if j - i + 1 >= 4:
                    spans.append((i + 1, j + 1))
                i = j + 1
            else:
                i += 1
        return spans

    c_1377 = cases[1377]
    c_1815 = cases[1815]
    c_3712 = cases[3712]

    meta = {}
    meta["1377"] = render_single_case(
        c_1377,
        key_residues_1idx=[1, 2, 4, 5, 8, 14, 16],
        templates=templates,
        out_dir=out_dir,
        tag="caseA_1377_toxic_helix",
        force_helix_ranges=detect_helical_spans(np.array(c_1377["ca_coords"])),
        extra_turns=[("x", 18.0)],
    )
    meta["1815"] = render_single_case(
        c_1815,
        key_residues_1idx=[1, 2, 5, 8, 10, 14, 18, 20],
        templates=templates,
        out_dir=out_dir,
        tag="caseB_1815_benign_cationic",
        force_helix_ranges=detect_helical_spans(np.array(c_1815["ca_coords"])),
    )
    meta["3712"] = render_single_case(
        c_3712,
        key_residues_1idx=[3, 7, 15, 26, 30, 34],
        templates=templates,
        out_dir=out_dir,
        tag="caseC_3712_toxic_knottin",
        force_helix_ranges=[(8, 18)],  # Render N/C termini as loops to highlight C3-C26 and C7-C30 bridges
        extra_turns=[("z", -12.0), ("x", 10.0)],
    )

    (out_dir / "case_label_coords.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cmd.quit()


if __name__ == "__main__":
    main()
