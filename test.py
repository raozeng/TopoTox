#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation, paired statistical testing, mechanistic attribution, and result
packaging across cross-validation benchmarks, baselines, and ablations.
"""

from __future__ import annotations

import argparse
import json
import math
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from dataset import load_benchmark_bundle, make_collate_fn
from model import (
    ABLATION_CONFIGS,
    BASELINE_REGISTRY,
    build_3d_topologies,
    build_model,
    center_valid_coordinates,
    compute_local_frames_and_sidechains,
)
from train import calculate_metrics

SCRIPT_DIR = Path(__file__).resolve().parent

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

METRIC_KEYS = [
    "Sensitivity",
    "Specificity",
    "FDR",
    "Accuracy",
    "F1",
    "MCC",
    "AUROC",
    "AUPRC",
    "Brier",
    "ECE",
]

MAIN_ORDER = [
    "full_model",
    "PeptiTox",
    "ToxMamba",
    "StrucToxNet",
    "GAT",
    "GraphSAGE",
    "ChebConv",
    "GCN",
    "ToxMSRC",
    "CAPTP",
    "ToxinPred3_ET",
    "ToxIBTL",
]

ABLATION_ORDER = [
    "full_model",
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
]


def _student_t_cdf_positive(t_abs: float, df: int) -> float:
    if df <= 0 or not math.isfinite(t_abs):
        return 0.5
    if t_abs == 0.0:
        return 0.5
    theta = math.atan(t_abs / math.sqrt(float(df)))
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    cos2 = cos_t * cos_t

    if df == 1:
        cdf = 0.5 + theta / math.pi
    elif df % 2 == 1:
        k = (df - 1) // 2
        term = 1.0
        total = 1.0
        for j in range(1, k):
            term *= (2.0 * j / (2.0 * j + 1.0)) * cos2
            total += term
        cdf = 0.5 + (theta + sin_t * cos_t * total) / math.pi
    else:
        k = df // 2
        term = 1.0
        total = 1.0
        for j in range(1, k):
            term *= ((2.0 * j - 1.0) / (2.0 * j)) * cos2
            total += term
        cdf = 0.5 + 0.5 * sin_t * total
    return max(0.0, min(1.0, cdf))


def paired_ttest_two_sided(x: List[float], y: List[float]) -> Dict[str, float]:
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    n = int(min(len(arr_x), len(arr_y)))
    if n < 2:
        return {"n": float(n), "t_stat": 0.0, "p_value": 1.0}
    diff = arr_x[:n] - arr_y[:n]
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    if sd_d < 1e-15:
        return {"n": float(n), "t_stat": 0.0, "p_value": 1.0 if abs(mean_d) < 1e-15 else 0.0}
    t_stat = mean_d / (sd_d / math.sqrt(float(n)))
    cdf = _student_t_cdf_positive(abs(t_stat), n - 1)
    p_val = max(0.0, min(1.0, 2.0 * (1.0 - cdf)))
    return {"n": float(n), "t_stat": float(t_stat), "p_value": float(p_val)}


def wilcoxon_signed_rank_two_sided(x: List[float], y: List[float]) -> Dict[str, float]:
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    n = int(min(len(arr_x), len(arr_y)))
    if n < 2:
        return {"n_nonzero": 0.0, "w_stat": 0.0, "p_value": 1.0}

    diff = arr_x[:n] - arr_y[:n]
    nz = diff[np.abs(diff) > 1e-12]
    m = int(len(nz))
    if m == 0:
        return {"n_nonzero": 0.0, "w_stat": 0.0, "p_value": 1.0}

    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz, kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    tie_sizes: List[int] = []
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs(abs_nz[order[j]] - abs_nz[order[i]]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j

    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    w_min = min(w_pos, w_neg)

    if m <= 25:
        int_r = [int(round(2.0 * float(r))) for r in ranks]
        target = int(round(2.0 * w_min))
        max_sum = sum(int_r)
        dp = np.zeros(max_sum + 1, dtype=np.float64)
        dp[0] = 1.0
        for r_val in int_r:
            dp[r_val:] += dp[:-r_val]
        tail_count = float(np.sum(dp[: target + 1]))
        p_val = min(1.0, max(0.0, 2.0 * tail_count / (2.0 ** m)))
        return {"n_nonzero": float(m), "w_stat": float(w_min), "p_value": float(p_val)}

    mean_w = m * (m + 1) / 4.0
    tie_corr = sum(t * (t * t - 1) for t in tie_sizes) / 48.0
    var_w = max(m * (m + 1) * (2 * m + 1) / 24.0 - tie_corr, 1e-12)
    z = (abs(w_min - mean_w) - 0.5) / math.sqrt(var_w)
    p_val = max(0.0, min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0))))
    return {"n_nonzero": float(m), "w_stat": float(w_min), "p_value": float(p_val)}


def sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return 0.0 if not math.isfinite(val) else val
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def compute_compact_curves(y_true: np.ndarray, y_prob: np.ndarray, n_grid: int = 101) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n_pos = max(int((y_t == 1).sum()), 1)
    n_neg = max(int((y_t == 0).sum()), 1)

    order = np.argsort(-y_p, kind="mergesort")
    t_sorted = y_t[order]
    tp = np.cumsum(t_sorted == 1)
    fp = np.cumsum(t_sorted == 0)
    tpr = np.r_[0.0, tp / n_pos, 1.0]
    fpr = np.r_[0.0, fp / n_neg, 1.0]
    prec = np.r_[1.0, tp / np.maximum(tp + fp, 1), float(n_pos / len(y_t))]
    rec = np.r_[0.0, tp / n_pos, 1.0]

    grid = np.linspace(0.0, 1.0, n_grid)
    roc_tpr = np.interp(grid, fpr, tpr)

    rec_unique, idx_unique = np.unique(rec, return_index=True)
    pr_prec = np.interp(grid, rec_unique, prec[idx_unique])

    bins = np.linspace(0.0, 1.0, 11)
    cal_pred, cal_true, cal_cnt = [], [], []
    for b in range(10):
        lo, hi = bins[b], bins[b + 1]
        in_b = (y_p >= lo) & (y_p <= hi) if b == 0 else (y_p > lo) & (y_p <= hi)
        cnt = int(np.sum(in_b))
        if cnt > 0:
            cal_pred.append(round(float(np.mean(y_p[in_b])), 5))
            cal_true.append(round(float(np.mean(y_t[in_b])), 5))
            cal_cnt.append(cnt)

    return {
        "grid": [round(float(g), 4) for g in grid],
        "roc_tpr": [round(float(v), 5) for v in roc_tpr],
        "pr_precision": [round(float(v), 5) for v in pr_prec],
        "calibration": {
            "mean_predicted_prob": cal_pred,
            "empirical_positive_rate": cal_true,
            "bin_counts": cal_cnt,
        },
    }


def _random_so3_matrix(seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(3, 3, generator=gen, dtype=torch.float32).to(device)
    q, r = torch.linalg.qr(mat)
    d = torch.diag(r).sign()
    d = torch.where(d == 0, torch.ones_like(d), d)
    q = q * d
    if float(torch.linalg.det(q).item()) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


@torch.no_grad()
def run_symmetry_and_mechanistic_audit(
    ckpt_path: Path,
    bundle: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model = build_model("TopoTox", "full_model").to(device).eval()
    fold_states: Dict[int, Dict[str, torch.Tensor]] = {}
    ckpt_meta: Dict[str, Any] = {}
    ckpt = None

    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"], strict=True)
            fold_states = ckpt.get("fold_state_dicts", {})
            ckpt_meta = {
                "mode": ckpt.get("mode"),
                "dataset": ckpt.get("dataset"),
                "seed": ckpt.get("seed"),
                "cv_mean_mcc": ckpt.get("cv_mean_mcc"),
                "num_parameters": ckpt.get("num_parameters"),
            }
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt, strict=True)

    collate_fn = make_collate_fn(bundle)
    n_total = len(bundle["sequences"])
    sample_idx = list(range(min(16, n_total)))
    batch = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in collate_fn(sample_idx).items()
    }

    base_logits = model(batch)
    p_base, ip_base, _ = build_3d_topologies(batch["coords_5atom"], batch["mask"], scan_topology="topo_4way")
    se3_diffs: List[float] = []
    perm_exact = True
    for r_seed in (101, 202, 303, 404, 505):
        R = _random_so3_matrix(r_seed, device)
        t_vec = torch.tensor([420.0, -980.0, 610.0], device=device, dtype=torch.float32).view(1, 1, 1, 3)
        rot_coords = (torch.matmul(batch["coords_5atom"], R) + t_vec) * batch["mask"][:, :, None, None].float()
        rot_batch = {**batch, "coords_5atom": rot_coords}
        rot_logits = model(rot_batch)
        se3_diffs.append(float((base_logits - rot_logits).abs().max().item()))
        p_rot, ip_rot, _ = build_3d_topologies(rot_coords, batch["mask"], scan_topology="topo_4way")
        if not (torch.equal(p_base, p_rot) and torch.equal(ip_base, ip_rot)):
            perm_exact = False

    pad_diffs: List[float] = []
    for b_i in range(min(8, len(sample_idx))):
        single_b = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in collate_fn([sample_idx[b_i]]).items()
        }
        single_logit = model(single_b)
        pad_diffs.append(float((base_logits[b_i : b_i + 1] - single_logit).abs().max().item()))

    refl_coords = -batch["coords_5atom"]
    refl_batch = {**batch, "coords_5atom": refl_coords}
    topo_chiral_diff = float((base_logits - model(refl_batch)).abs().mean().item())

    structox_model = build_model("StrucToxNet").to(device).eval()
    st_base = structox_model(batch)
    st_refl = structox_model(refl_batch)
    structox_chiral_diff = float((st_base - st_refl).abs().max().item())

    symmetry_audit = {
        "checkpoint_loaded": bool(ckpt_path.is_file()),
        "checkpoint_meta": ckpt_meta,
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "se3_max_abs_logit_diff": float(max(se3_diffs)),
        "se3_mean_abs_logit_diff": float(np.mean(se3_diffs)),
        "se3_topology_permutation_exact": bool(perm_exact),
        "padding_max_abs_logit_diff": float(max(pad_diffs) if pad_diffs else 0.0),
        "chiral_reflection_mean_abs_logit_diff_topomamba": topo_chiral_diff,
        "chiral_reflection_max_abs_logit_diff_structoxnet": structox_chiral_diff,
    }

    pep_to_fold: Dict[int, int] = {}
    splits = bundle.get("splits", {})
    if "peptitox_5fold" in splits:
        for fd in splits["peptitox_5fold"]["folds"]:
            f_id = int(fd["fold"])
            for r_id in fd["test"]:
                pep_to_fold[int(r_id)] = f_id

    rep_cases = bundle.get("representative_cases", [])
    case_exports: List[Dict[str, Any]] = []
    for rc in rep_cases:
        rid = int(rc["row_id"])
        f_id = pep_to_fold.get(rid, 1)
        if f_id in fold_states:
            model.load_state_dict(fold_states[f_id], strict=True)
        cb = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in collate_fn([rid]).items()
        }
        logit = model(cb, record_diagnostics=True)
        prob = float(torch.sigmoid(logit[0]).item())
        L = int(cb["lengths"][0].item())
        Xc = center_valid_coordinates(cb["coords_5atom"], cb["mask"])
        _, _, anchor = compute_local_frames_and_sidechains(Xc, cb["mask"])

        imp = (
            model.last_residue_importance[0, :L].cpu().numpy().tolist()
            if model.last_residue_importance is not None
            else [1.0 / L] * L
        )
        delta_4 = model.last_delta_mean[0, :, :L].cpu().numpy().tolist() if model.last_delta_mean is not None else []
        opp_4 = model.last_dipole_opp[0, :, :L].cpu().numpy().tolist() if model.last_dipole_opp is not None else []
        sdist_4 = model.last_step_dist[0, :, :L].cpu().numpy().tolist() if model.last_step_dist is not None else []
        perms_4 = model.last_perms[0, :, :L].cpu().numpy().tolist() if model.last_perms is not None else []

        case_exports.append(
            {
                **rc,
                "outer_test_fold": f_id,
                "predicted_prob": round(prob, 5),
                "residue_importance": [round(float(v), 5) for v in imp],
                "ca_coords": np.round(Xc[0, :L, 1, :].cpu().numpy(), 3).tolist(),
                "anchor_coords": np.round(anchor[0, :L, :].cpu().numpy(), 3).tolist(),
                "trajectory_perms": perms_4,
                "step_distances_angstrom": [[round(float(x), 4) for x in row] for row in sdist_4],
                "head_delta_horizon": [[round(float(x), 5) for x in row] for row in delta_4],
                "head_dipole_opposition": [[round(float(x), 5) for x in row] for row in opp_4],
            }
        )

    pop_n = min(n_total, 512)
    step_pop_idx = np.linspace(0, n_total - 1, pop_n, dtype=np.int64).tolist()
    head_names = ["head0_N_to_C", "head1_C_to_N", "head2_Core_to_Surface", "head3_Surface_to_Core"]
    dist_bins = [(0.0, 4.0, "0_to_4A"), (4.0, 7.5, "4_to_7.5A"), (7.5, 11.0, "7.5_to_11A"), (11.0, 50.0, "11A_plus")]

    head_dist_vals: Dict[int, List[np.ndarray]] = {h: [] for h in range(4)}
    head_delta_vals: Dict[int, List[np.ndarray]] = {h: [] for h in range(4)}
    dipole_by_group: Dict[str, List[float]] = {}
    norm_by_group: Dict[str, List[float]] = {}

    if ckpt is not None and isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"], strict=True)

    for start in range(0, len(step_pop_idx), 64):
        sub_idx = step_pop_idx[start : start + 64]
        pb = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in collate_fn(sub_idx).items()
        }
        _ = model(pb, record_diagnostics=True)
        if model.last_delta_mean is None or model.last_step_dist is None:
            continue
        m_np = pb["mask"].cpu().numpy()
        dt_np = model.last_delta_mean.cpu().numpy()
        sd_np = model.last_step_dist.cpu().numpy()
        op_np = model.last_dipole_opp.cpu().numpy() if model.last_dipole_opp is not None else None
        nm_np = model.last_dipole_norm.cpu().numpy() if model.last_dipole_norm is not None else None
        lbl_np = pb["labels"].cpu().numpy().astype(int)
        cys_np = pb["cysteines"].cpu().numpy().astype(int)

        for b_i in range(len(sub_idx)):
            Lb = int(m_np[b_i].sum())
            if Lb > 1:
                for h in range(4):
                    head_dist_vals[h].append(sd_np[b_i, h, 1:Lb])
                    head_delta_vals[h].append(dt_np[b_i, h, 1:Lb])
            if op_np is not None and nm_np is not None and Lb > 0:
                band = "C0" if cys_np[b_i] == 0 else ("C1_2" if cys_np[b_i] <= 2 else "C3plus")
                cls_tag = "toxic" if lbl_np[b_i] == 1 else "nontoxic"
                for key in (f"all_{cls_tag}", f"{band}_{cls_tag}"):
                    dipole_by_group.setdefault(key, []).append(float(op_np[b_i, 2:4, :Lb].mean()))
                    norm_by_group.setdefault(key, []).append(float(nm_np[b_i, 2:4, :Lb].mean()))

    horizon_vs_jump: Dict[str, Any] = {}
    for h, h_name in enumerate(head_names):
        if not head_dist_vals[h]:
            continue
        d_cat = np.concatenate(head_dist_vals[h])
        dt_cat = np.concatenate(head_delta_vals[h])
        bin_summary = {}
        for lo, hi, b_label in dist_bins:
            sel = (d_cat >= lo) & (d_cat < hi)
            if int(np.sum(sel)) > 0:
                bin_summary[b_label] = {
                    "step_count": int(np.sum(sel)),
                    "mean_step_dist_A": round(float(np.mean(d_cat[sel])), 4),
                    "mean_delta": round(float(np.mean(dt_cat[sel])), 5),
                    "std_delta": round(float(np.std(dt_cat[sel])), 5),
                }
        horizon_vs_jump[h_name] = {
            "overall_mean_step_dist_A": round(float(np.mean(d_cat)), 4),
            "overall_mean_delta": round(float(np.mean(dt_cat)), 5),
            "overall_half_life_steps": round(float(math.log(2.0) / max(float(np.mean(dt_cat)), 1e-6)), 3),
            "distance_bins": bin_summary,
        }

    dipole_summary = {
        grp: {
            "count": len(vals),
            "opposition_cos_mean": round(float(np.mean(vals)), 5),
            "opposition_cos_std": round(float(np.std(vals)), 5),
            "dipole_norm_mean": round(float(np.mean(norm_by_group[grp])), 5),
            "dipole_norm_std": round(float(np.std(norm_by_group[grp])), 5),
        }
        for grp, vals in dipole_by_group.items()
        if len(vals) > 0
    }

    mechanistic = {
        "symmetry_audit": symmetry_audit,
        "horizon_vs_3d_jump": horizon_vs_jump,
        "dipole_amphipathic_summary": dipole_summary,
        "representative_cases": case_exports,
    }
    return symmetry_audit, mechanistic


@torch.no_grad()
def run_efficiency_benchmark(bundle: Dict[str, Any], device: torch.device, is_dry_run: bool = False) -> List[Dict[str, Any]]:
    collate_fn = make_collate_fn(bundle)
    n_total = len(bundle["sequences"])
    idx_1 = [0]
    idx_b = [i % n_total for i in range(64)]
    batch_1 = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in collate_fn(idx_1).items()}
    batch_64 = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in collate_fn(idx_b).items()}

    bench_models = ["TopoTox"] + list(BASELINE_REGISTRY.keys())
    n_warmup = 1 if is_dry_run else 3
    n_iters = 2 if is_dry_run else 8

    rows: List[Dict[str, Any]] = []
    for m_name in bench_models:
        model = build_model(m_name, "full_model" if m_name == "TopoTox" else None).to(device).eval()
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        for _ in range(n_warmup):
            _ = model(batch_1)
            _ = model(batch_64)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(batch_1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_1_ms = 1000.0 * (time.perf_counter() - t0) / n_iters

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t1 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(batch_64)
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        else:
            peak_mb = round(n_params * 4.0 / (1024.0 * 1024.0), 2)
        lat_64_ms = 1000.0 * (time.perf_counter() - t1) / n_iters
        throughput = 64.0 / max(lat_64_ms / 1000.0, 1e-6)

        len_scaling: Dict[str, float] = {}
        if m_name in ("TopoTox", "PeptiTox"):
            for L_syn in (15, 25, 35, 50):
                syn_b = {
                    "esm_emb": torch.randn(32, L_syn, 1280, device=device),
                    "coords_5atom": torch.cumsum(torch.randn(32, L_syn, 1, 3, device=device) * 2.0, dim=1)
                    + torch.randn(32, L_syn, 5, 3, device=device) * 0.8,
                    "aa_ids": torch.randint(1, 21, (32, L_syn), device=device),
                    "mask": torch.ones((32, L_syn), dtype=torch.bool, device=device),
                    "physico_6d": torch.zeros((32, L_syn, 6), device=device),
                    "blosum62": torch.zeros((32, L_syn, 20), device=device),
                    "aaindex_summary": torch.zeros((32, L_syn, 20), device=device),
                    "fegs_global": torch.zeros((32, 420), device=device),
                }
                _ = model(syn_b)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ts = time.perf_counter()
                for _ in range(n_iters):
                    _ = model(syn_b)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                len_scaling[f"L{L_syn}_ms"] = round(1000.0 * (time.perf_counter() - ts) / n_iters, 3)

        rows.append(
            {
                "model": "TopoTox (Ours)" if m_name == "TopoTox" else m_name,
                "variant": "full_model" if m_name == "TopoTox" else m_name,
                "device": str(device),
                "trainable_parameters": n_params,
                "params_millions": round(n_params / 1e6, 3),
                "latency_bs1_ms": round(lat_1_ms, 3),
                "latency_bs64_ms": round(lat_64_ms, 3),
                "throughput_peptides_per_sec": round(throughput, 1),
                "peak_memory_mb": round(peak_mb, 2),
                **len_scaling,
            }
        )
        del model
    return rows


def _aggregate_variant_group(
    runs: List[Dict[str, Any]],
    ref_runs: Optional[List[Dict[str, Any]]],
    results_dir: Path,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Dict[str, float]]]:
    runs_sorted = sorted(runs, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in runs_sorted]
    first = runs_sorted[0]

    seed_means: Dict[str, List[float]] = {k: [] for k in METRIC_KEYS}
    fold_flat: Dict[Tuple[int, int], Dict[str, float]] = {}

    for r in runs_sorted:
        s = int(r["seed"])
        for k in METRIC_KEYS:
            seed_means[k].append(float(r["fold_mean"][k]))
        for fm in r["fold_metrics"]:
            fold_flat[(s, int(fm["fold"]))] = {k: float(fm[k]) for k in METRIC_KEYS}

    metrics_agg: Dict[str, Dict[str, float]] = {}
    for k in METRIC_KEYS:
        vals_seed = np.asarray(seed_means[k], dtype=np.float64)
        vals_all_folds = np.asarray([v[k] for v in fold_flat.values()], dtype=np.float64)
        mean_v = float(np.mean(vals_seed))
        std_seed = float(np.std(vals_seed, ddof=1)) if len(vals_seed) > 1 else float(np.std(vals_all_folds, ddof=1))
        std_fold = float(np.std(vals_all_folds, ddof=1)) if len(vals_all_folds) > 1 else 0.0
        ci95 = 1.96 * std_fold / math.sqrt(max(len(vals_all_folds), 1))
        metrics_agg[k] = {
            "mean": round(mean_v, 6),
            "std": round(std_seed, 6),
            "fold_std": round(std_fold, 6),
            "ci95": round(ci95, 6),
        }

    stat_tests: Dict[str, Any] = {}
    deltas_vs_full: Dict[str, float] = {}
    if ref_runs is not None and first["variant"] != "full_model":
        ref_flat: Dict[Tuple[int, int], Dict[str, float]] = {}
        ref_seed_means: Dict[str, List[float]] = {k: [] for k in METRIC_KEYS}
        for rr in sorted(ref_runs, key=lambda x: int(x["seed"])):
            rs = int(rr["seed"])
            for k in METRIC_KEYS:
                ref_seed_means[k].append(float(rr["fold_mean"][k]))
            for fm in rr["fold_metrics"]:
                ref_flat[(rs, int(fm["fold"]))] = {k: float(fm[k]) for k in METRIC_KEYS}

        common_keys = sorted(set(fold_flat.keys()) & set(ref_flat.keys()))
        for k in ("MCC", "AUROC", "AUPRC", "F1", "FDR", "Specificity", "Sensitivity", "Accuracy"):
            deltas_vs_full[f"delta_{k}"] = round(
                float(np.mean(seed_means[k]) - np.mean(ref_seed_means[k])), 6
            )
            if len(common_keys) >= 2:
                ref_vec = [ref_flat[ck][k] for ck in common_keys]
                cur_vec = [fold_flat[ck][k] for ck in common_keys]
                tt = paired_ttest_two_sided(ref_vec, cur_vec)
                wx = wilcoxon_signed_rank_two_sided(ref_vec, cur_vec)
                stat_tests[k] = {
                    "paired_n": int(len(common_keys)),
                    "t_stat": round(tt["t_stat"], 4),
                    "p_ttest": tt["p_value"],
                    "w_stat": round(wx["w_stat"], 4),
                    "p_wilcoxon": wx["p_value"],
                }

    prob_stack: List[np.ndarray] = []
    oof_labels: Optional[np.ndarray] = None
    oof_cys: Optional[np.ndarray] = None
    oof_len: Optional[np.ndarray] = None
    for r in runs_sorted:
        npz_rel = r.get("oof_npz_file")
        if npz_rel:
            npz_path = results_dir / npz_rel
            if npz_path.is_file():
                with np.load(npz_path) as z:
                    prob_stack.append(z["oof_probs"].astype(np.float64))
                    oof_labels = z["oof_labels"].astype(np.int64)
                    oof_cys = z["oof_cysteines"].astype(np.int64)
                    oof_len = z["oof_lengths"].astype(np.int64)

    curves_out: Optional[Dict[str, Any]] = None
    strata_out: Dict[str, Dict[str, float]] = {}
    if prob_stack and oof_labels is not None:
        mean_oof_prob = np.mean(np.stack(prob_stack, axis=0), axis=0)
        curves_out = compute_compact_curves(oof_labels, mean_oof_prob)
        if oof_cys is not None and oof_len is not None:
            s_masks = {
                "C0": oof_cys == 0,
                "C1_2": (oof_cys >= 1) & (oof_cys <= 2),
                "C3plus": oof_cys >= 3,
                "len_13_20": oof_len <= 20,
                "len_21_35": (oof_len >= 21) & (oof_len <= 35),
                "len_36_50": oof_len >= 36,
            }
            for s_name, s_mask in s_masks.items():
                if int(np.sum(s_mask)) >= 2:
                    strata_out[s_name] = {
                        "count": int(np.sum(s_mask)),
                        **calculate_metrics(oof_labels[s_mask], mean_oof_prob[s_mask], threshold=0.5),
                    }

    summary_entry = {
        "dataset": first["dataset"],
        "variant": first["variant"],
        "display_name": first["display_name"],
        "category": first["category"],
        "use_ranking": first.get("use_ranking", False),
        "use_platt": first.get("use_platt", False),
        "seeds": seeds,
        "num_seeds": len(seeds),
        "num_fold_runs": len(fold_flat),
        "trainable_parameters": int(first.get("trainable_parameters", 0)),
        "mean_runtime_seconds": round(float(np.mean([r["runtime_seconds"] for r in runs_sorted])), 2),
        "metrics": metrics_agg,
        "deltas_vs_full_model": deltas_vs_full,
        "statistical_tests_vs_full_model": stat_tests,
        "strata_metrics": strata_out,
        "learning_curve": first.get("learning_curve", []),
    }
    return summary_entry, curves_out, strata_out


def _entries_to_dataframe(entries: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for e in entries:
        row: Dict[str, Any] = {
            "Dataset": e["dataset"],
            "Variant": e["variant"],
            "Method": e["display_name"],
            "Category": e["category"],
            "Seeds": len(e["seeds"]),
            "FoldRuns": e["num_fold_runs"],
            "Parameters": e["trainable_parameters"],
            "RuntimeSec": e["mean_runtime_seconds"],
        }
        for k in METRIC_KEYS:
            row[f"{k}_mean"] = e["metrics"][k]["mean"]
            row[f"{k}_std"] = e["metrics"][k]["std"]
        st_mcc = e.get("statistical_tests_vs_full_model", {}).get("MCC", {})
        st_auc = e.get("statistical_tests_vs_full_model", {}).get("AUROC", {})
        row["p_ttest_MCC"] = st_mcc.get("p_ttest", np.nan)
        row["p_wilcoxon_MCC"] = st_mcc.get("p_wilcoxon", np.nan)
        row["p_ttest_AUROC"] = st_auc.get("p_ttest", np.nan)
        row["p_wilcoxon_AUROC"] = st_auc.get("p_wilcoxon", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def run_evaluation_and_summary(
    results_dir: Path,
    data_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    verify: bool = True,
    package: bool = False,
    bundle_out: Optional[Path] = None,
) -> Dict[str, Any]:
    runs_dir = results_dir / "runs"
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    run_files = sorted(runs_dir.glob("*.json")) if runs_dir.is_dir() else []
    if not run_files:
        raise FileNotFoundError(f"No completed run JSON files found in {runs_dir}!")

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    modes_seen: set[str] = set()
    for rf in run_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        modes_seen.add(str(data.get("mode", "full")))
        grouped.setdefault((data["dataset"], data["variant"]), []).append(data)

    is_dry_run = "dry-run" in modes_seen and "full" not in modes_seen
    bundle = load_benchmark_bundle(data_dir=data_dir)
    best_ckpt_path = ckpt_dir / "best.pth"

    datasets_summary: Dict[str, Any] = {}
    all_curves: Dict[str, Any] = {}
    strata_rows: List[Dict[str, Any]] = []

    for ds_name in ("peptitox_5fold", "peptitox_edit80", "peptitox_edit50"):
        ref_runs = grouped.get((ds_name, "full_model"))
        ds_variants: Dict[str, Dict[str, Any]] = {}
        ds_curves: Dict[str, Any] = {}

        ds_keys = [v for (d, v) in grouped.keys() if d == ds_name]
        if not ds_keys:
            continue

        for var_name in sorted(ds_keys):
            entry, curves_v, strata_v = _aggregate_variant_group(
                grouped[(ds_name, var_name)], ref_runs=ref_runs, results_dir=results_dir
            )
            ds_variants[var_name] = entry
            if curves_v is not None and var_name in set(MAIN_ORDER + ["wo_module1", "wo_module2", "wo_module3"]):
                ds_curves[var_name] = curves_v
            for s_key, s_vals in strata_v.items():
                strata_rows.append(
                    {
                        "Dataset": ds_name,
                        "Variant": var_name,
                        "Method": entry["display_name"],
                        "Stratum": s_key,
                        **s_vals,
                    }
                )

        main_entries = [ds_variants[v] for v in MAIN_ORDER if v in ds_variants]
        abl_entries = [ds_variants[v] for v in ABLATION_ORDER if v in ds_variants]

        if main_entries:
            _entries_to_dataframe(main_entries).to_csv(
                tables_dir / f"table_main_{ds_name}.csv", index=False, float_format="%.6f"
            )
        if abl_entries:
            _entries_to_dataframe(abl_entries).to_csv(
                tables_dir / f"table_ablations_{ds_name}.csv", index=False, float_format="%.6f"
            )

        datasets_summary[ds_name] = {
            "main_comparison": main_entries,
            "ablation_study": abl_entries,
            "all_variants": ds_variants,
        }
        all_curves[ds_name] = ds_curves

    if strata_rows:
        pd.DataFrame(strata_rows).to_csv(tables_dir / "table_strata_analysis.csv", index=False, float_format="%.6f")

    symmetry_audit, mechanistic = run_symmetry_and_mechanistic_audit(best_ckpt_path, bundle, device)
    eff_rows = run_efficiency_benchmark(bundle, device, is_dry_run=is_dry_run)
    pd.DataFrame(eff_rows).to_csv(tables_dir / "table_efficiency.csv", index=False)

    (results_dir / "curve_data.json").write_text(
        json.dumps(sanitize_json_obj(all_curves), indent=2), encoding="utf-8"
    )
    (results_dir / "mechanistic_analysis.json").write_text(
        json.dumps(sanitize_json_obj(mechanistic), indent=2), encoding="utf-8"
    )
    (results_dir / "efficiency_benchmark.json").write_text(
        json.dumps(sanitize_json_obj({"benchmarks": eff_rows}), indent=2), encoding="utf-8"
    )

    master_summary = sanitize_json_obj(
        {
            "project": "TopoTox",
            "mode": "dry-run" if is_dry_run else "full",
            "total_completed_run_files": len(run_files),
            "decision_threshold": 0.5,
            "symmetry_and_checkpoint_audit": symmetry_audit,
            "datasets": datasets_summary,
            "efficiency_summary": eff_rows,
        }
    )
    summary_path = results_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(master_summary, indent=2), encoding="utf-8")
    print(f"[test.py] Saved master metrics_summary.json -> {summary_path} ({len(run_files)} run files)", flush=True)

    if verify:
        raw_text = summary_path.read_text(encoding="utf-8")
        has_nan = ("NaN" in raw_text) or ("Infinity" in raw_text)
        best_exists = best_ckpt_path.is_file() and best_ckpt_path.stat().st_size > 0
        se3_ok = float(symmetry_audit["se3_max_abs_logit_diff"]) < 1e-3
        pad_ok = float(symmetry_audit["padding_max_abs_logit_diff"]) < 1e-4

        integrity = sanitize_json_obj(
            {
                "status": "PASSED" if (not has_nan and best_exists and se3_ok and pad_ok) else "FAILED",
                "mode": "dry-run" if is_dry_run else "full",
                "completed_runs": len(run_files),
                "zero_nan_or_inf": not has_nan,
                "best_pth_exists": best_exists,
                "best_pth_path": "checkpoints/best.pth",
                "best_pth_size_mb": round(best_ckpt_path.stat().st_size / (1024 * 1024), 3) if best_exists else 0.0,
                "se3_invariance_passed": se3_ok,
                "se3_max_abs_logit_diff": symmetry_audit["se3_max_abs_logit_diff"],
                "padding_invariance_passed": pad_ok,
                "padding_max_abs_logit_diff": symmetry_audit["padding_max_abs_logit_diff"],
                "chiral_reflection_topomamba": symmetry_audit["chiral_reflection_mean_abs_logit_diff_topomamba"],
                "chiral_reflection_structoxnet": symmetry_audit["chiral_reflection_max_abs_logit_diff_structoxnet"],
                "tables_generated": sorted([p.name for p in tables_dir.glob("*.csv")]),
            }
        )
        integrity_path = results_dir / "integrity_report.json"
        integrity_path.write_text(json.dumps(integrity, indent=2), encoding="utf-8")
        if integrity["status"] != "PASSED":
            raise RuntimeError(f"Integrity verification failed: {integrity}")
        print(
            f"[VERIFY] PASSED | runs={len(run_files)} | best.pth={integrity['best_pth_size_mb']} MB | "
            f"SE(3) max diff={symmetry_audit['se3_max_abs_logit_diff']:.2e} | "
            f"pad max diff={symmetry_audit['padding_max_abs_logit_diff']:.2e} | "
            f"chiral L/D={symmetry_audit['chiral_reflection_mean_abs_logit_diff_topomamba']:.4f}",
            flush=True,
        )

    if package:
        if not best_ckpt_path.is_file() or best_ckpt_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Cannot package results without non-empty checkpoints/best.pth at {best_ckpt_path}!"
            )
        target_tar = bundle_out if bundle_out is not None else (SCRIPT_DIR / "experiment_results_bundle.tar.gz")
        target_tar.parent.mkdir(parents=True, exist_ok=True)
        resolved_tar = target_tar.resolve()

        def _filter_results(ti: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
            name = Path(ti.name).name
            if name.endswith(".tar.gz") or name.startswith(".partial__") or name.startswith(".tmp_") or "__pycache__" in ti.name:
                return None
            return ti

        with tarfile.open(resolved_tar, "w:gz") as tar:
            tar.add(results_dir, arcname="results", filter=_filter_results)
            tar.add(best_ckpt_path, arcname="checkpoints/best.pth")
            for ds_tag in ("peptitox_5fold", "peptitox_edit80", "peptitox_edit50"):
                extra_ckpt = ckpt_dir / f"best_{ds_tag}.pth"
                if extra_ckpt.is_file():
                    tar.add(extra_ckpt, arcname=f"checkpoints/{extra_ckpt.name}")

        size_mb = round(resolved_tar.stat().st_size / (1024 * 1024), 2)
        print(f"[PACKAGE] Created {resolved_tar} ({size_mb} MB) including results/ and checkpoints/best.pth", flush=True)

    return master_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate, audit, verify, and package TopoTox results.")
    p.add_argument("--results-dir", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--ckpt-dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--package", action="store_true")
    p.add_argument("--bundle-out", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    res_dir = Path(args.results_dir) if args.results_dir else (SCRIPT_DIR / "results")
    is_dry = "dry_run" in str(res_dir).lower()
    dat_dir = Path(args.data_dir) if args.data_dir else (SCRIPT_DIR / ("data_dry_run" if is_dry else "data"))
    ck_dir = Path(args.ckpt_dir) if args.ckpt_dir else (SCRIPT_DIR / "checkpoints")
    dev = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_out = Path(args.bundle_out) if args.bundle_out else None

    run_evaluation_and_summary(
        results_dir=res_dir,
        data_dir=dat_dir,
        ckpt_dir=ck_dir,
        device=dev,
        verify=True,
        package=args.package,
        bundle_out=b_out,
    )


if __name__ == "__main__":
    main()

