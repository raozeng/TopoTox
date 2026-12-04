#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset preprocessing and ESM2-650M / ESMFold 5-atom feature hydration for TopoTox.

Full mode (`python3 prepare_data.py --mode full`) builds 5-fold cross-validation splits
(stratified, <80% identity, and <50% identity), pre-computes sequence and physicochemical
tensors for all 3,864 peptides, and hydrates ESM-2 embeddings and 5-atom coordinates.
Dry-run mode (`--mode dry-run`) creates a small 40-peptide test set in a separate folder.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = SCRIPT_DIR / "data" / "raw"
DEFAULT_PROCESSED_DIR = SCRIPT_DIR / "data" / "processed"
DEFAULT_DRY_RUN_DIR = SCRIPT_DIR / "data_dry_run"

MAX_PEPTIDE_LEN = 50
ESM2_DIM = 1280
CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID: Dict[str, int] = {aa: idx + 1 for idx, aa in enumerate(CANONICAL_AA)}  # 1..20, 0 = PAD

EXPECTED_RAW_HASHES: Dict[str, str] = {
    "merged_data_ordered_seq_label": "9010298453052cab1fea606cccfa9d2e7ff3ebbdfb3dd07823f9e647f8880980",
    "edit80_split42.json": "e0be42b77b715073904d3b3ef633f4973c953e79c7462db857738033256246c6",
    "aaindex1.csv": "4b7f5632eb715ebd0af999030b9db493cb12982e57a9762c3b3f624b49829240",
}

# 6-D residue physicochemical descriptors computed for the 23-D global features of the
# ToxinPred3_ET baseline (TopoTox itself uses its internal Eisenberg 1984 + charge/class/Cys
# lookup buffer _PHYSICO_RAW in model.py, matching Eq. 1 of the manuscript):
#   [p_hyd (Kyte-Doolittle / 4.5 in [-1, 1]),
#    p_chg (approximate fractional side-chain charge at pH 7.4 in [-1, +1]),
#    p_vol (normalized van der Waals volume in [0, 1]),
#    p_pol (normalized Grantham polarity in [-1, 1]),
#    p_hlx (normalized Chou-Fasman alpha-helix propensity in [-1, 1]),
#    p_amp (normalized Eisenberg 1982 consensus hydrophobicity in [-1, 1])]
_KD_HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
_NET_CHARGE_PH74 = {
    "A": 0.0, "C": 0.0, "D": -1.0, "E": -1.0, "F": 0.0,
    "G": 0.0, "H": 0.1, "I": 0.0, "K": 1.0, "L": 0.0,
    "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0, "R": 1.0,
    "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
}
_VDW_VOLUME = {
    "A": 67.0, "C": 86.0, "D": 91.0, "E": 109.0, "F": 135.0,
    "G": 48.0, "H": 118.0, "I": 124.0, "K": 135.0, "L": 124.0,
    "M": 124.0, "N": 96.0, "P": 90.0, "Q": 114.0, "R": 148.0,
    "S": 73.0, "T": 93.0, "V": 105.0, "W": 163.0, "Y": 141.0,
}
_GRANTHAM_POLARITY = {
    "A": 8.1, "C": 5.5, "D": 13.0, "E": 12.3, "F": 5.2,
    "G": 9.0, "H": 10.4, "I": 5.2, "K": 11.3, "L": 4.9,
    "M": 5.7, "N": 11.6, "P": 8.0, "Q": 10.5, "R": 10.5,
    "S": 9.2, "T": 8.6, "V": 5.9, "W": 5.4, "Y": 6.2,
}
_CHOU_FASMAN_HELIX = {
    "A": 1.42, "C": 0.70, "D": 1.01, "E": 1.51, "F": 1.13,
    "G": 0.57, "H": 1.00, "I": 1.08, "K": 1.16, "L": 1.21,
    "M": 1.45, "N": 0.67, "P": 0.57, "Q": 1.11, "R": 0.98,
    "S": 0.77, "T": 0.83, "V": 1.06, "W": 1.08, "Y": 0.69,
}
_EISENBERG_1982_CONSENSUS = {
    "A": 0.25, "C": 0.04, "D": -0.72, "E": -0.62, "F": 0.61,
    "G": 0.16, "H": -0.40, "I": 0.73, "K": -1.10, "L": 0.53,
    "M": 0.26, "N": -0.64, "P": -0.07, "Q": -0.69, "R": -1.76,
    "S": -0.26, "T": -0.18, "V": 0.54, "W": 0.37, "Y": 0.02,
}

# Standard NCBI BLOSUM62 matrix (reordered to CANONICAL_AA in build_blosum62_lookup)
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_RAW_ROWS = [
    [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0],  # A
    [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3],  # R
    [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3],  # N
    [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3],  # D
    [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],  # C
    [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2],  # Q
    [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2],  # E
    [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3],  # G
    [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3],  # H
    [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3],  # I
    [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1],  # L
    [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2],  # K
    [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1],  # M
    [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1],  # F
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2],  # P
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2],  # S
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0],  # T
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3],  # W
    [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1],  # Y
    [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4],  # V
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cysteine_band(c_count: int) -> str:
    if c_count == 0:
        return "C0"
    if c_count <= 2:
        return "C1_2"
    return "C3plus"


def build_physico_lookup() -> np.ndarray:
    """Returns [21, 6] float32 lookup table (row 0 = PAD zeros, rows 1..20 = CANONICAL_AA)."""
    table = np.zeros((21, 6), dtype=np.float32)
    for idx, aa in enumerate(CANONICAL_AA, start=1):
        hyd = _KD_HYDROPATHY[aa] / 4.5  # [-1, 1]
        chg = _NET_CHARGE_PH74[aa]  # [-1, +1]
        vol = (_VDW_VOLUME[aa] - 48.0) / (163.0 - 48.0)  # [0, 1]
        pol = 2.0 * (_GRANTHAM_POLARITY[aa] - 4.9) / (13.0 - 4.9) - 1.0  # [-1, 1]
        hlx = 2.0 * (_CHOU_FASMAN_HELIX[aa] - 0.57) / (1.51 - 0.57) - 1.0  # [-1, 1]
        amp = 2.0 * (_EISENBERG_1982_CONSENSUS[aa] - (-1.76)) / (0.73 - (-1.76)) - 1.0  # [-1, 1]
        table[idx] = np.array([hyd, chg, vol, pol, hlx, amp], dtype=np.float32)
    return table


def build_blosum62_lookup() -> np.ndarray:
    """Returns [21, 20] float32 BLOSUM62 lookup table ordered by CANONICAL_AA (scaled by 1/5)."""
    raw = np.array(_BLOSUM62_RAW_ROWS, dtype=np.float32) / 5.0
    perm = [_BLOSUM62_ORDER.index(aa) for aa in CANONICAL_AA]
    reordered = raw[np.ix_(perm, perm)]  # [20, 20]
    table = np.zeros((21, 20), dtype=np.float32)
    table[1:] = reordered
    return table


def build_aaindex_summary_lookup(aaindex_csv: Path, n_components: int = 20) -> np.ndarray:
    """
    Computes a deterministic, sign-stabilized 20-D SVD summary over all 553 standardized
    physicochemical indices in `aaindex1.csv`. Returns [21, 20] float32 lookup (row 0 = PAD zeros).
    """
    df = pd.read_csv(aaindex_csv)
    cols = list(CANONICAL_AA)
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"aaindex1.csv missing amino acid columns: {missing_cols}")
    mat = df[cols].to_numpy(dtype=np.float64)  # [553, 20]
    row_mean = mat.mean(axis=1, keepdims=True)
    row_std = mat.std(axis=1, keepdims=True)
    row_std = np.where(row_std < 1e-8, 1.0, row_std)
    z = ((mat - row_mean) / row_std).T  # [20, 553]
    u, s, vt = np.linalg.svd(z, full_matrices=False)  # u: [20, 20], s: [20], vt: [20, 553]
    # Deterministic sign convention: make largest-magnitude entry of each right singular vector positive
    for k in range(u.shape[1]):
        pivot = int(np.argmax(np.abs(vt[k])))
        if vt[k, pivot] < 0:
            u[:, k] = -u[:, k]
    coords = u[:, :n_components] * (s[:n_components] / math.sqrt(mat.shape[0]))
    table = np.zeros((21, n_components), dtype=np.float32)
    table[1:] = coords.astype(np.float32)
    return table


def compute_fegs_composition(seq: str) -> np.ndarray:
    """Computes 420-D global composition feature vector: 20-D AAC + 400-D DPC."""
    vec = np.zeros(420, dtype=np.float32)
    L = len(seq)
    if L == 0:
        return vec
    for ch in seq:
        idx = AA_TO_ID[ch] - 1
        vec[idx] += 1.0 / L
    if L > 1:
        denom = float(L - 1)
        for i in range(L - 1):
            a = AA_TO_ID[seq[i]] - 1
            b = AA_TO_ID[seq[i + 1]] - 1
            vec[20 + a * 20 + b] += 1.0 / denom
    return vec


def verify_raw_files(raw_dir: Path) -> Dict[str, str]:
    """Verifies presence, untruncated counts, and SHA256 hashes of raw benchmark files."""
    required = ["merged_data.csv", "edit80_split42.json", "aaindex1.csv"]
    hashes: Dict[str, str] = {}
    for fname in required:
        p = raw_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing required raw benchmark file: {p}")
        digest = sha256_file(p)
        hashes[fname] = digest
        if fname in EXPECTED_RAW_HASHES and digest != EXPECTED_RAW_HASHES[fname]:
            raise ValueError(
                f"SHA256 mismatch for {fname}: expected {EXPECTED_RAW_HASHES[fname]}, got {digest}"
            )

    df = pd.read_csv(raw_dir / "merged_data.csv")
    if len(df) != 3864:
        raise ValueError(f"Expected 3864 peptides in merged_data.csv, got {len(df)}")
    canonical_bytes = df[["sequence", "label"]].to_csv(index=False, lineterminator="\n").encode("utf-8")
    ordered_sha = hashlib.sha256(canonical_bytes).hexdigest()
    if ordered_sha != EXPECTED_RAW_HASHES["merged_data_ordered_seq_label"]:
        raise ValueError(
            f"Ordered sequence/label SHA256 mismatch in merged_data.csv: {ordered_sha}"
        )
    hashes["merged_data_ordered_seq_label"] = ordered_sha

    for opt_name in ["feature_hashes.json", "selected_cases.csv"]:
        opt_p = raw_dir / opt_name
        if opt_p.is_file():
            hashes[opt_name] = sha256_file(opt_p)
    return hashes


def build_both_5fold_splits(
    sequences: List[str],
    labels: np.ndarray,
    edit80_json_path: Path,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Build 5-fold cross-validation splits (stratified, <80% ID, and <50% ID) over the 3,864 peptides:
      1. `peptitox_5fold`: StratifiedKFold(n_splits=5, shuffle=True, random_state=42) outer test folds
         (matching PeptiTox/main.py 1-to-1) + inner 20% StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
         held out from `tr_val` for checkpoint selection and L2-Platt calibration.
      2. `peptitox_edit80`: Cluster-disjoint <80% Levenshtein homology 5-fold splits from `edit80_split42.json`.
    Returns `(splits_dict, group_ids_array)`.
    """
    n_total = len(sequences)
    indices = np.arange(n_total, dtype=np.int64)

    # 1. Official PeptiTox 5-fold stratified split
    outer_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    strat_folds: List[Dict[str, Any]] = []
    strat_test_union: set[int] = set()
    for fold_idx, (tr_val_idx, test_idx) in enumerate(outer_skf.split(indices, labels), start=1):
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        tr_sub, val_sub = next(inner_skf.split(tr_val_idx, labels[tr_val_idx]))
        train_idx = np.sort(tr_val_idx[tr_sub]).tolist()
        val_idx = np.sort(tr_val_idx[val_sub]).tolist()
        test_list = np.sort(test_idx).tolist()

        s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_list)
        if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
            raise RuntimeError(f"peptitox_5fold fold {fold_idx} has overlapping train/val/test indices!")
        if len(s_tr) + len(s_va) + len(s_te) != n_total:
            raise RuntimeError(f"peptitox_5fold fold {fold_idx} does not partition {n_total} peptides!")
        strat_test_union |= s_te

        strat_folds.append(
            {
                "fold": fold_idx,
                "train": train_idx,
                "val": val_idx,
                "validation": val_idx,
                "test": test_list,
            }
        )
    if len(strat_test_union) != n_total:
        raise RuntimeError("peptitox_5fold outer test folds do not cover all 3864 peptides!")

    # 2. Homology-deconfounded <80% identity 5-fold split
    e80_raw = json.loads(edit80_json_path.read_text(encoding="utf-8"))
    if e80_raw.get("ordered_sequence_label_sha256") != EXPECTED_RAW_HASHES["merged_data_ordered_seq_label"]:
        raise ValueError("edit80_split42.json sequence/label SHA256 does not match merged_data.csv!")
    rows_meta = e80_raw["rows"]
    if len(rows_meta) != n_total:
        raise ValueError(f"edit80_split42.json row count mismatch: {len(rows_meta)} vs {n_total}")

    group_ids = np.zeros(n_total, dtype=np.int64)
    for idx, r in enumerate(rows_meta):
        if r["sequence"] != sequences[idx] or int(r["label"]) != int(labels[idx]):
            raise ValueError(f"Row {idx} mismatch between merged_data.csv and edit80_split42.json")
        group_ids[idx] = int(r["group"])

    edit80_folds: List[Dict[str, Any]] = []
    edit80_test_union: set[int] = set()
    for fd in e80_raw["folds"]:
        fold_idx = int(fd["fold"])
        train_idx = [int(i) for i in fd["train"]]
        val_idx = [int(i) for i in fd["validation"]]
        test_list = [int(i) for i in fd["test"]]

        s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_list)
        if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
            raise RuntimeError(f"peptitox_edit80 fold {fold_idx} has overlapping train/val/test indices!")
        if len(s_tr) + len(s_va) + len(s_te) != n_total:
            raise RuntimeError(f"peptitox_edit80 fold {fold_idx} does not partition {n_total} peptides!")

        g_tr = set(group_ids[train_idx].tolist())
        g_va = set(group_ids[val_idx].tolist())
        g_te = set(group_ids[test_list].tolist())
        if (g_tr & g_va) or (g_tr & g_te) or (g_va & g_te):
            raise RuntimeError(f"peptitox_edit80 fold {fold_idx} has homology cluster leakage!")

        edit80_test_union |= s_te
        edit80_folds.append(
            {
                "fold": fold_idx,
                "train": train_idx,
                "val": val_idx,
                "validation": val_idx,
                "test": test_list,
            }
        )
    if len(edit80_test_union) != n_total:
        raise RuntimeError("peptitox_edit80 outer test folds do not cover all 3864 peptides!")

    splits = {
        "peptitox_5fold": {
            "protocol": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) + 20% inner stratified validation",
            "total_samples": n_total,
            "num_folds": 5,
            "folds": strat_folds,
        },
        "peptitox_edit80": {
            "protocol": "StratifiedGroupKFold (<80% Levenshtein sequence identity, 3138 clusters)",
            "total_samples": n_total,
            "num_clusters": int(len(np.unique(group_ids))),
            "num_folds": 5,
            "audit": e80_raw.get("audit", {}),
            "folds": edit80_folds,
        },
    }

    # 3. Strict <50% remote-homology cluster-disjoint 5-fold split (optional if splits_edit50.json exists)
    edit50_json_path = edit80_json_path.parent / "splits_edit50.json"
    if edit50_json_path.is_file():
        e50_raw = json.loads(edit50_json_path.read_text(encoding="utf-8"))
        if e50_raw.get("ordered_sequence_label_sha256") != EXPECTED_RAW_HASHES["merged_data_ordered_seq_label"]:
            raise ValueError("splits_edit50.json sequence/label SHA256 does not match merged_data.csv!")
        g50 = np.asarray(e50_raw["group_ids"], dtype=np.int64)
        e50_folds: List[Dict[str, Any]] = []
        e50_union: set[int] = set()
        for fd in e50_raw["folds"]:
            f_i = int(fd["fold"])
            tr_i = [int(i) for i in fd["train"]]
            va_i = [int(i) for i in fd.get("val", fd.get("validation", []))]
            te_i = [int(i) for i in fd["test"]]
            s_tr, s_va, s_te = set(tr_i), set(va_i), set(te_i)
            if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
                raise RuntimeError(f"peptitox_edit50 fold {f_i} has overlapping train/val/test indices!")
            if len(s_tr) + len(s_va) + len(s_te) != n_total:
                raise RuntimeError(f"peptitox_edit50 fold {f_i} does not partition {n_total} peptides!")
            gt, gv, gte = set(g50[tr_i].tolist()), set(g50[va_i].tolist()), set(g50[te_i].tolist())
            if (gt & gv) or (gt & gte) or (gv & gte):
                raise RuntimeError(f"peptitox_edit50 fold {f_i} has <50% cluster leakage!")
            e50_union |= s_te
            e50_folds.append({"fold": f_i, "train": tr_i, "val": va_i, "validation": va_i, "test": te_i})
        if len(e50_union) != n_total:
            raise RuntimeError("peptitox_edit50 outer test folds do not cover all 3864 peptides!")
        splits["peptitox_edit50"] = {
            "protocol": e50_raw.get("protocol", "Strict <50% Levenshtein connected-component cluster-disjoint 5-fold CV"),
            "total_samples": n_total,
            "num_clusters": int(e50_raw["n_clusters"]),
            "max_cluster_size": int(e50_raw["max_cluster_size"]),
            "num_folds": 5,
            "group_ids": g50.tolist(),
            "folds": e50_folds,
        }

    return splits, group_ids


def select_representative_case_indices(
    sequences: List[str],
    labels: np.ndarray,
    cysteines: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Selects 12 deterministic representative peptides inside `merged_data.csv`
    (2 toxic + 2 non-toxic across each cysteine band `C0`, `C1_2`, `C3plus`)
    for mechanistic attribution & 3D dipole visualization in `test.py`.
    """
    selected: List[Dict[str, Any]] = []
    for band in ["C0", "C1_2", "C3plus"]:
        for lbl in [1, 0]:
            cands: List[Tuple[float, int]] = []
            for idx, seq in enumerate(sequences):
                if int(labels[idx]) != lbl or cysteine_band(int(cysteines[idx])) != band:
                    continue
                L = len(seq)
                if not (18 <= L <= 42):
                    continue
                # Score amphipathic / structural richness deterministically
                k_r = (seq.count("K") + seq.count("R")) / L
                hyd = sum(seq.count(a) for a in "ILVFWMA") / L
                score = k_r + hyd + 0.01 * int(cysteines[idx])
                cands.append((score, -idx))
            cands.sort(reverse=True)
            for _, neg_idx in cands[:2]:
                row_idx = -neg_idx
                selected.append(
                    {
                        "row_id": int(row_idx),
                        "sequence": sequences[row_idx],
                        "label": int(labels[row_idx]),
                        "length": int(len(sequences[row_idx])),
                        "cysteine_count": int(cysteines[row_idx]),
                        "cysteine_band": band,
                    }
                )
    return selected


_SKIP_SCAN_EXACT = {
    "proc",
    "sys",
    "dev",
    "usr",
    "lib",
    "lib64",
    "etc",
    "var",
    "opt",
    "run",
    "tmp",
    "boot",
    "sbin",
    "bin",
    "site-packages",
    "node_modules",
    "checkpoints",
    "results",
    "__pycache__",
}


def _shallow_discover_host_caches(
    max_depth: int = 3,
    dry_resolved: Optional[Path] = None,
) -> Tuple[List[Path], List[Path]]:
    """
    Fast bounded directory scan (`max_depth=3`) across standard GPU server storage mounts to
    discover any folder containing `esm_embedding` or `structure_local`, as well as any sibling
    pre-hydrated `peptitox_esm_3d_hydrated.pt` cache.
    """
    scan_roots = [
        SCRIPT_DIR.parent.parent,
        Path("/data"),
        Path("/autodl-tmp"),
        Path("/hy-tmp"),
        Path("/root"),
        Path("/home"),
    ]
    found_feature_dirs: List[Path] = []
    found_hydrated_files: List[Path] = []
    visited_dirs: set[str] = set()

    def _should_skip_dir_name(name: str) -> bool:
        if not name or name.startswith("."):
            return True
        low = name.lower()
        if low in _SKIP_SCAN_EXACT:
            return True
        if "conda" in low or "venv" in low or "dry_run" in low:
            return True
        return False

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            rc = cur.resolve()
        except OSError:
            return
        if dry_resolved is not None and (rc == dry_resolved or dry_resolved in rc.parents):
            return
        if "dry_run" in str(rc).lower():
            return
        rc_str = str(rc)
        if rc_str in visited_dirs:
            return
        visited_dirs.add(rc_str)

        try:
            with os.scandir(rc_str) as it:
                entries = list(it)
        except OSError:
            return

        has_feat_subdir = False
        subdirs: List[Path] = []
        for entry in entries:
            ename = entry.name
            try:
                if entry.is_dir(follow_symlinks=False):
                    if ename in ("esm_embedding", "structure_local"):
                        has_feat_subdir = True
                    elif depth < max_depth and not _should_skip_dir_name(ename):
                        subdirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False) and ename == "peptitox_esm_3d_hydrated.pt":
                    found_hydrated_files.append(Path(entry.path))
            except OSError:
                continue

        if has_feat_subdir:
            found_feature_dirs.append(cur)

        for sd in subdirs:
            _walk(sd, depth + 1)

    for root in scan_roots:
        try:
            if root.is_dir():
                _walk(root, 0)
        except OSError:
            continue

    return found_feature_dirs, found_hydrated_files


def get_candidate_server_feature_roots(allow_dry_run: bool = False, dry_run_dir: Optional[Path] = None) -> List[Path]:
    """
    Returns ordered candidate directories containing `esm_embedding/{seq}.pt` and
    `structure_local/{seq}.tensor`, excluding dry-run directories in `full` mode.
    """
    if allow_dry_run:
        base = dry_run_dir if dry_run_dir is not None else DEFAULT_DRY_RUN_DIR
        return [base / "features"]

    dry_resolved = (dry_run_dir or DEFAULT_DRY_RUN_DIR).resolve()
    candidates: List[Path] = []
    for env_key in ("PEPTI_DATA_ROOT", "PEPTI_DEV_DATA_ROOT"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val))

    home = Path.home()
    candidates.extend(
        [
            SCRIPT_DIR / "Data",
            SCRIPT_DIR.parent / "Data",
            SCRIPT_DIR.parent.parent / "Data",
            Path("/data/Data"),
            Path("/data/PeptideToxicity/Data"),
            Path("/data/PeptiMamba3D_official/Data"),
            Path("/data/PeptiMamba3D/Data"),
            Path("/data/PeptiTox/Data"),
            Path("/root/autodl-tmp/Data"),
            Path("/root/autodl-tmp/PeptideToxicity/Data"),
            Path("/root/autodl-tmp/PeptiMamba3D_official/Data"),
            Path("/root/autodl-tmp/PeptiMamba3D/Data"),
            Path("/root/autodl-tmp/PeptiTox/Data"),
            Path("/hy-tmp/Data"),
            Path("/hy-tmp/PeptideToxicity/Data"),
            Path("/hy-tmp/PeptiMamba3D_official/Data"),
            Path("/hy-tmp/PeptiMamba3D/Data"),
            Path("/hy-tmp/PeptiTox/Data"),
            Path("/root/Data"),
            Path("/root/PeptideToxicity/Data"),
            Path("/root/PeptiMamba3D_official/Data"),
            Path("/root/PeptiMamba3D/Data"),
            Path("/root/PeptiTox/Data"),
            Path("$HOME/PeptiMamba3D_official/Data"),
            Path("$HOME/PeptiMamba3D/Data"),
            Path("$HOME/Peptitoxnew/Data"),
            Path("$HOME/PeptiTox/Data"),
            home / "PeptiMamba3D_official" / "Data",
            home / "PeptiMamba3D" / "Data",
            home / "Peptitoxnew" / "Data",
            home / "PeptiTox" / "Data",
        ]
    )

    scanned_dirs, _ = _shallow_discover_host_caches(max_depth=3, dry_resolved=dry_resolved)
    candidates.extend(scanned_dirs)

    deduped: List[Path] = []
    seen: set[str] = set()
    for c in candidates:
        try:
            rc = c.resolve()
        except Exception:
            rc = c
        if rc == dry_resolved or dry_resolved in rc.parents or "dry_run" in str(rc).lower():
            continue
        key = str(rc)
        if key not in seen:
            seen.add(key)
            deduped.append(c)
    return deduped


def load_raw_tensor_safe(path: Path) -> torch.Tensor:
    """Loads a float32 tensor from `.pt` or `.tensor` saved via torch.save or np.save."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing feature tensor file: {path}")
    for weights_only in (True, False):
        try:
            obj = torch.load(path, map_location="cpu", weights_only=weights_only)
            if isinstance(obj, torch.Tensor):
                return obj.detach().cpu().float()
            if isinstance(obj, np.ndarray):
                return torch.from_numpy(np.ascontiguousarray(obj, dtype=np.float32))
        except Exception:
            continue
    arr = np.load(path, allow_pickle=False)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def _portable_path_str(path_obj: Optional[Path]) -> Optional[str]:
    """Serialize paths near SCRIPT_DIR as relative paths for portability."""
    if path_obj is None:
        return None
    try:
        resolved = path_obj.resolve()
        if resolved == SCRIPT_DIR or SCRIPT_DIR in resolved.parents:
            return str(resolved.relative_to(SCRIPT_DIR))
        home_dir = Path.home().resolve()
        if resolved == home_dir or home_dir in resolved.parents:
            return "~/" + str(resolved.relative_to(home_dir))
        for anc in list(SCRIPT_DIR.parents)[:4]:
            if resolved == anc or anc in resolved.parents:
                return os.path.relpath(str(resolved), str(SCRIPT_DIR))
    except Exception:
        pass
    return str(path_obj)


def _find_valid_sibling_hydrated_cache(
    sequences: List[str],
    target_hydrated_path: Path,
    dry_run_dir: Optional[Path] = None,
) -> Optional[Path]:
    """
    Checks if a valid 3,864-peptide `peptitox_esm_3d_hydrated.pt` already exists in a sibling
    folder on `/data`, `/root`, `/autodl-tmp`, `/hy-tmp`, or `/home` (excluding dry-run directories).
    """
    dry_resolved = (dry_run_dir or DEFAULT_DRY_RUN_DIR).resolve()
    try:
        target_resolved = target_hydrated_path.resolve()
    except OSError:
        target_resolved = target_hydrated_path

    _, hydrated_candidates = _shallow_discover_host_caches(max_depth=3, dry_resolved=dry_resolved)
    n_total = len(sequences)
    seen: set[str] = set()

    for cand in hydrated_candidates:
        try:
            rc = cand.resolve()
        except OSError:
            continue
        if rc == target_resolved or "dry_run" in str(rc).lower():
            continue
        rc_s = str(rc)
        if rc_s in seen or not rc.is_file():
            continue
        seen.add(rc_s)
        try:
            hyd_obj = torch.load(rc, map_location="cpu", weights_only=False)
            if (
                isinstance(hyd_obj, dict)
                and hyd_obj.get("sequences") == sequences
                and isinstance(hyd_obj.get("esm_emb"), torch.Tensor)
                and isinstance(hyd_obj.get("coords_5atom"), torch.Tensor)
                and tuple(hyd_obj["esm_emb"].shape) == (n_total, MAX_PEPTIDE_LEN, ESM2_DIM)
                and tuple(hyd_obj["coords_5atom"].shape) == (n_total, MAX_PEPTIDE_LEN, 5, 3)
                and bool(torch.isfinite(hyd_obj["esm_emb"]).all())
                and bool(torch.isfinite(hyd_obj["coords_5atom"]).all())
            ):
                return rc
        except Exception:
            continue
    return None


def resolve_server_feature_root(
    sequences: List[str],
    allow_dry_run: bool = False,
    dry_run_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """
    Detects a host directory containing `esm_embedding/{seq}.pt` and `structure_local/{seq}.tensor`.
    """
    candidates = get_candidate_server_feature_roots(allow_dry_run=allow_dry_run, dry_run_dir=dry_run_dir)
    best_root: Optional[Path] = None
    best_esm = 0
    best_geo = 0
    checked: List[str] = []

    for cand in candidates:
        if not cand.is_dir():
            continue
        esm_dir = cand / "esm_embedding"
        geo_dir = cand / "structure_local"
        if not esm_dir.is_dir() and not geo_dir.is_dir():
            continue
        checked.append(_portable_path_str(cand) or "")
        esm_cnt = sum(1 for s in sequences if (esm_dir / f"{s}.pt").is_file()) if esm_dir.is_dir() else 0
        geo_cnt = sum(1 for s in sequences if (geo_dir / f"{s}.tensor").is_file()) if geo_dir.is_dir() else 0
        if esm_cnt + geo_cnt > best_esm + best_geo:
            best_root = cand
            best_esm = esm_cnt
            best_geo = geo_cnt
        if esm_cnt == len(sequences) and geo_cnt == len(sequences):
            break

    return best_root, {
        "feature_root": _portable_path_str(best_root),
        "esm_found": int(best_esm),
        "structure_found": int(best_geo),
        "total_expected": int(len(sequences)),
        "complete": bool(best_esm == len(sequences) and best_geo == len(sequences)),
        "checked_existing_dirs": checked,
    }


def parse_pdb_to_5atom(pdb_str: str, seq: str) -> np.ndarray:
    """
    Parses an ESMFold PDB string into `[L, 5, 3]` float32 heavy-atom coordinates `[N, CA, C, O, R]`,
    where `R = CA` for Glycine (`'G'`) or empty side chain, and heavy side-chain centroid otherwise.
    """
    L = len(seq)
    backbone_names = {"N", "CA", "C", "O"}
    res_atoms: Dict[int, Dict[str, np.ndarray]] = {idx: {} for idx in range(L)}
    res_sc: Dict[int, List[np.ndarray]] = {idx: [] for idx in range(L)}

    for line in pdb_str.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        if not atom_name or atom_name == "OXT":
            continue
        elem_col = line[76:78].strip() if len(line) >= 78 else ""
        element = (elem_col or atom_name[0]).upper()
        if element == "H":
            continue
        try:
            res_seq = int(line[22:26].strip()) - 1
        except ValueError:
            continue
        if not (0 <= res_seq < L):
            continue
        xyz = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=np.float32,
        )
        if atom_name in backbone_names:
            res_atoms[res_seq][atom_name] = xyz
        else:
            res_sc[res_seq].append(xyz)

    coords = np.zeros((L, 5, 3), dtype=np.float32)
    for r_i, aa in enumerate(seq):
        if "CA" not in res_atoms[r_i]:
            raise ValueError(f"Missing CA atom at residue {r_i + 1} ({aa}) while parsing PDB of length {L}")
        ca = res_atoms[r_i]["CA"]
        coords[r_i, 0] = res_atoms[r_i].get("N", ca)
        coords[r_i, 1] = ca
        coords[r_i, 2] = res_atoms[r_i].get("C", ca)
        coords[r_i, 3] = res_atoms[r_i].get("O", ca)
        if aa == "G" or len(res_sc[r_i]) == 0:
            coords[r_i, 4] = ca
        else:
            coords[r_i, 4] = np.mean(np.stack(res_sc[r_i], axis=0), axis=0)

    if coords.shape != (L, 5, 3) or not np.isfinite(coords).all():
        raise ValueError(f"Non-finite or malformed 5-atom array {coords.shape} parsed for {seq}")
    return coords


def _ensure_hf_extraction_deps() -> None:
    """
    Ensures pure-PyTorch HuggingFace ESM2 & ESMFold dependencies (`transformers`, `accelerate`,
    `safetensors`, `huggingface_hub`, `scipy`) are installed, with automatic Mainland China PyPI
    mirror fallback (`tuna.tsinghua.edu.cn`, `mirrors.aliyun.com`) if needed.
    """

    def _deps_ok() -> bool:
        try:
            import accelerate  # noqa: F401
            import huggingface_hub  # noqa: F401
            import safetensors  # noqa: F401
            import scipy  # noqa: F401
            import transformers

            return hasattr(transformers, "EsmForProteinFolding") and hasattr(transformers, "EsmModel")
        except Exception:
            return False

    if _deps_ok():
        return

    req_pkgs = [
        "transformers>=4.35.0",
        "accelerate>=0.26.0",
        "safetensors>=0.4.0",
        "huggingface_hub>=0.20.0",
        "scipy>=1.10.0",
    ]
    pip_sources: List[Tuple[str, List[str]]] = [
        ("default PyPI", ["--timeout", "15", "--retries", "1"]),
        (
            "Tsinghua TUNA mirror",
            [
                "-i",
                "https://pypi.tuna.tsinghua.edu.cn/simple",
                "--trusted-host",
                "pypi.tuna.tsinghua.edu.cn",
                "--timeout",
                "20",
            ],
        ),
        (
            "Aliyun mirror",
            [
                "-i",
                "https://mirrors.aliyun.com/pypi/simple/",
                "--trusted-host",
                "mirrors.aliyun.com",
                "--timeout",
                "20",
            ],
        ),
    ]
    print(f"[deps] Installing HuggingFace extraction packages: {req_pkgs}", flush=True)
    last_err = ""
    for label, extra_args in pip_sources:
        cmd = [sys.executable, "-m", "pip", "install", "-q", *extra_args, *req_pkgs]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        importlib.invalidate_caches()
        if proc.returncode == 0 and _deps_ok():
            print(f"[deps] Successfully installed HuggingFace extraction packages via {label}.", flush=True)
            return
        last_err = (proc.stderr or proc.stdout or "").strip()[-500:]
        print(f"[deps] pip install via {label} failed, trying next mirror...", flush=True)

    if not _deps_ok():
        raise RuntimeError(
            f"Failed to auto-install HuggingFace ESM2/ESMFold dependencies ({req_pkgs}). Last pip output: {last_err}"
        )


def _download_hf_repo(repo_id: str, cache_dir: Path) -> str:
    """
    Resolves `repo_id` from local HF cache first; otherwise probes `HF_ENDPOINT`,
    `https://hf-mirror.com` (fast Mainland China mirror), and `https://huggingface.co`,
    downloading PyTorch/safetensors weights into `cache_dir` (`out_root / ".hf_cache"`).
    """
    from huggingface_hub import snapshot_download

    ignore_pats = ["*.h5", "*.ot", "*.msgpack", "tf_model*", "flax_model*"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 0. Fast offline check for pre-downloaded local HF model folders (e.g., models/esmfold_v1_offline)
    repo_short = repo_id.split("/")[-1].lower()
    offline_model_roots = [
        SCRIPT_DIR / "models",
        SCRIPT_DIR.parent / "models",
    ]
    if SCRIPT_DIR.parent.is_dir():
        for sib in SCRIPT_DIR.parent.iterdir():
            if sib.is_dir() and (sib / "models").is_dir():
                offline_model_roots.append(sib / "models")
    seen_om: set[str] = set()
    for mroot in offline_model_roots:
        if not mroot.is_dir():
            continue
        for cand_m in sorted(mroot.iterdir()):
            if not cand_m.is_dir():
                continue
            cname = cand_m.name.lower()
            matched = (
                ("esmfold" in repo_short and "esmfold" in cname)
                or ("esm2" in repo_short and "esm2" in cname)
                or (repo_short in cname)
            )
            if not matched:
                continue
            r_s = str(cand_m.resolve())
            if r_s in seen_om:
                continue
            seen_om.add(r_s)
            has_weights = any(cand_m.glob("*.safetensors")) or any(cand_m.glob("*.bin"))
            if (cand_m / "config.json").is_file() and has_weights:
                print(f"[hf-offline] Using pre-staged offline model for {repo_id} -> {cand_m}", flush=True)
                return str(cand_m)

    # 1. Fast offline check in `cache_dir`, sibling host `.hf_cache` dirs, and default user HF cache
    extra_caches: List[Optional[str]] = [str(cache_dir), None]
    for base_cand in [
        SCRIPT_DIR / "Data" / ".hf_cache",
        SCRIPT_DIR.parent / "Data" / ".hf_cache",
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("/data/Data/.hf_cache"),
        Path("/root/autodl-tmp/Data/.hf_cache"),
        Path("/hy-tmp/Data/.hf_cache"),
    ]:
        if base_cand.is_dir():
            extra_caches.append(str(base_cand))
    if SCRIPT_DIR.parent.is_dir():
        for sib in SCRIPT_DIR.parent.iterdir():
            if sib.is_dir():
                for sub_d in ("Data", "Data_external", "Data_mutagenesis"):
                    c_hf = sib / sub_d / ".hf_cache"
                    if c_hf.is_dir():
                        extra_caches.append(str(c_hf))

    seen_c: set[Optional[str]] = set()
    for local_cache in extra_caches:
        if local_cache in seen_c:
            continue
        seen_c.add(local_cache)
        try:
            local_dir = snapshot_download(
                repo_id=repo_id,
                cache_dir=local_cache,
                local_files_only=True,
                ignore_patterns=ignore_pats,
            )
            if local_dir and (Path(local_dir) / "config.json").is_file():
                print(f"[hf-cache] Using locally cached {repo_id} -> {local_dir}", flush=True)
                return str(local_dir)
        except Exception:
            continue

    # 2. Build deduplicated candidate endpoints with reachability probe
    raw_eps = [
        (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/"),
        "https://hf-mirror.com",
        "https://huggingface.co",
    ]
    endpoints: List[str] = []
    for ep in raw_eps:
        if ep and ep not in endpoints:
            endpoints.append(ep)

    reachable: List[str] = []
    unreachable: List[str] = []
    for ep in endpoints:
        probe_url = f"{ep}/facebook/esm2_t33_650M_UR50D/resolve/main/config.json"
        try:
            req = urllib.request.Request(probe_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                if int(getattr(resp, "status", 200)) < 400:
                    reachable.append(ep)
                    continue
        except Exception:
            pass
        unreachable.append(ep)

    ordered_endpoints = reachable + unreachable
    sig_params = inspect.signature(snapshot_download).parameters
    supports_endpoint_kw = "endpoint" in sig_params
    prev_hf_ep = os.environ.get("HF_ENDPOINT")

    last_exc: Optional[Exception] = None
    for ep in ordered_endpoints:
        for attempt in (1, 2):
            try:
                print(
                    f"[hf-download] Downloading {repo_id} via {ep} into {cache_dir} (attempt {attempt}/2)...",
                    flush=True,
                )
                os.environ["HF_ENDPOINT"] = ep
                dl_kwargs: Dict[str, Any] = {
                    "repo_id": repo_id,
                    "cache_dir": str(cache_dir),
                    "local_files_only": False,
                    "ignore_patterns": ignore_pats,
                }
                if supports_endpoint_kw:
                    dl_kwargs["endpoint"] = ep
                out_dir = snapshot_download(**dl_kwargs)
                if prev_hf_ep is None:
                    os.environ.pop("HF_ENDPOINT", None)
                else:
                    os.environ["HF_ENDPOINT"] = prev_hf_ep
                print(f"[hf-download] Ready: {repo_id} -> {out_dir}", flush=True)
                return str(out_dir)
            except Exception as exc:
                last_exc = exc
                print(f"[hf-download] {ep} attempt {attempt} failed: {exc}", flush=True)
                time.sleep(1.5)

    if prev_hf_ep is None:
        os.environ.pop("HF_ENDPOINT", None)
    else:
        os.environ["HF_ENDPOINT"] = prev_hf_ep
    raise RuntimeError(
        f"Unable to download {repo_id} from any HuggingFace endpoint ({ordered_endpoints}): {last_exc}"
    )


def reuse_sibling_named_feature_cache(
    folder_name: str,
    target_root: Path,
    sequences: Optional[List[str]] = None,
    include_pdbs: bool = False,
) -> Dict[str, int]:
    """
    Discovers sibling host directories named `folder_name` (e.g., `Data_external`, `Data_mutagenesis`)
    from prior runs on the same GPU server and hardlinks/copies existing `.pt`, `.tensor`, and `.pdb`
    files into `target_root` so zero peptides are folded twice.
    """
    candidates: List[Path] = []
    if SCRIPT_DIR.parent.is_dir():
        candidates.append(SCRIPT_DIR.parent / folder_name)
        for sib in sorted(SCRIPT_DIR.parent.iterdir()):
            if sib.is_dir() and sib.resolve() != SCRIPT_DIR.resolve():
                c = sib / folder_name
                if c.is_dir():
                    candidates.append(c)
    for base_r in (
        Path.home(),
        Path("$HOME/PeptideToxicityA"),
        Path("/data"),
        Path("/root/autodl-tmp"),
        Path("/hy-tmp"),
    ):
        if base_r.is_dir():
            c = base_r / folder_name
            if c.is_dir():
                candidates.append(c)
            try:
                for sub in base_r.iterdir():
                    if sub.is_dir() and not sub.name.startswith("."):
                        c2 = sub / folder_name
                        if c2.is_dir():
                            candidates.append(c2)
            except OSError:
                pass

    target_resolved = target_root.resolve()
    seq_set = set(sequences) if sequences is not None else None
    copied = {"esm": 0, "geo": 0, "pdb": 0}
    seen_roots: set[str] = set()

    subdirs = [("esm_embedding", ".pt", "esm"), ("structure_local", ".tensor", "geo")]
    if include_pdbs:
        subdirs.append(("pdbs", ".pdb", "pdb"))

    for cand in candidates:
        try:
            rc = cand.resolve()
        except OSError:
            continue
        if rc == target_resolved or "dry_run" in str(rc).lower():
            continue
        if str(rc) in seen_roots or not rc.is_dir():
            continue
        seen_roots.add(str(rc))

        for sub_name, ext, stat_key in subdirs:
            src_sub = rc / sub_name
            if not src_sub.is_dir():
                continue
            dst_sub = target_root / sub_name
            dst_sub.mkdir(parents=True, exist_ok=True)
            for fp in src_sub.glob(f"*{ext}"):
                if seq_set is not None and fp.stem not in seq_set:
                    continue
                dst_fp = dst_sub / fp.name
                if dst_fp.is_file():
                    continue
                try:
                    os.link(fp, dst_fp)
                except OSError:
                    shutil.copy2(fp, dst_fp)
                copied[stat_key] += 1

    if sum(copied.values()) > 0:
        print(
            f"[cache-reuse:{folder_name}] Reused sibling host caches -> "
            f"esm={copied['esm']}, geo={copied['geo']}, pdb={copied['pdb']} into {target_root}",
            flush=True,
        )
    return copied


def _atomic_torch_save(obj: Any, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".tmp_{os.getpid()}_{dst_path.name}"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, dst_path)


def _write_extraction_status(
    status_path: Path,
    stage: str,
    esm_done: int,
    geo_done: int,
    total: int,
    t0: float,
    eta_sec: float,
    device: str,
) -> None:
    payload = {
        "stage": stage,
        "esm_done": int(esm_done),
        "geo_done": int(geo_done),
        "total": int(total),
        "elapsed_sec": round(float(time.perf_counter() - t0), 1),
        "eta_sec": round(float(max(0.0, eta_sec)), 1),
        "device": str(device),
    }
    tmp_path = status_path.parent / f".tmp_{os.getpid()}_extraction_status.json"
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, status_path)


def extract_esm2_and_esmfold_if_missing(
    sequences: List[str],
    out_root: Path,
    device: str = "cuda",
    esm2_model_dir: Optional[str] = None,
    esmfold_model_dir: Optional[str] = None,
    save_pdbs: bool = False,
) -> None:
    """
    Pure-PyTorch HuggingFace `transformers` extractor for fresh GPU hosts lacking pre-extracted
    caches. Extracts frozen `facebook/esm2_t33_650M_UR50D` `[L, 1280]` float32 embeddings and
    `facebook/esmfold_v1` 5-atom `[N, CA, C, O, R]` `[L, 5, 3]` float32 structures with automatic
    `hf-mirror.com` fallback, `/data` `.hf_cache` storage, equal-length batching, and crash-safe
    per-peptide resume. When `save_pdbs=True`, also persists raw ESMFold `.pdb` files in `out_root/pdbs/`.
    """
    unique_seqs = list(dict.fromkeys(sequences))
    total_seqs = len(unique_seqs)

    esm_dir = out_root / "esm_embedding"
    geo_dir = out_root / "structure_local"
    pdb_dir = out_root / "pdbs"
    hf_cache_dir = out_root / ".hf_cache"
    status_path = out_root / "extraction_status.json"
    esm_dir.mkdir(parents=True, exist_ok=True)
    geo_dir.mkdir(parents=True, exist_ok=True)
    if save_pdbs:
        pdb_dir.mkdir(parents=True, exist_ok=True)

    missing_esm = [s for s in unique_seqs if not (esm_dir / f"{s}.pt").is_file()]
    missing_geo = [
        s for s in unique_seqs
        if (not (geo_dir / f"{s}.tensor").is_file()) or (save_pdbs and not (pdb_dir / f"{s}.pdb").is_file())
    ]
    esm_done = total_seqs - len(missing_esm)
    geo_done = total_seqs - len(missing_geo)

    if not missing_esm and not missing_geo:
        return

    global_t0 = time.perf_counter()
    _ensure_hf_extraction_deps()

    # Extract ESM2-650M embeddings (facebook/esm2_t33_650M_UR50D, [L, 1280])
    if missing_esm:
        _write_extraction_status(
            status_path, "downloading_esm2", esm_done, geo_done, total_seqs, global_t0, 0.0, device
        )
        print(
            f"[extract:ESM2-650M] Preparing to extract {len(missing_esm)}/{total_seqs} peptides on {device}...",
            flush=True,
        )
        esm_stage_t0 = time.perf_counter()
        esm_newly_done = 0

        try:
            from transformers import AutoTokenizer, EsmModel

            resolved_esm2 = esm2_model_dir or _download_hf_repo("facebook/esm2_t33_650M_UR50D", hf_cache_dir)
            tokenizer = AutoTokenizer.from_pretrained(resolved_esm2)
            try:
                esm_model = EsmModel.from_pretrained(
                    resolved_esm2, add_pooling_layer=False, low_cpu_mem_usage=True
                )
            except Exception:
                esm_model = EsmModel.from_pretrained(resolved_esm2, add_pooling_layer=False)
            esm_model = esm_model.to(device).eval()

            by_len_esm: Dict[int, List[str]] = {}
            for s in missing_esm:
                by_len_esm.setdefault(len(s), []).append(s)

            batch_sz = 64
            last_log_done = esm_done
            with torch.no_grad():
                for seq_len in sorted(by_len_esm.keys()):
                    bucket = by_len_esm[seq_len]
                    for i in range(0, len(bucket), batch_sz):
                        batch_seqs = bucket[i : i + batch_sz]
                        toks = tokenizer(
                            batch_seqs,
                            return_tensors="pt",
                            padding=True,
                            add_special_tokens=True,
                        ).to(device)
                        reps = esm_model(**toks).last_hidden_state
                        for b_idx, seq in enumerate(batch_seqs):
                            emb = reps[b_idx, 1 : 1 + len(seq)].detach().cpu().float()
                            if emb.shape != (len(seq), ESM2_DIM) or not torch.isfinite(emb).all():
                                raise ValueError(
                                    f"Invalid ESM2 embedding extracted for {seq}: shape={tuple(emb.shape)}"
                                )
                            _atomic_torch_save(emb, esm_dir / f"{seq}.pt")
                        esm_done += len(batch_seqs)
                        esm_newly_done += len(batch_seqs)
                        elapsed_s = max(1e-3, time.perf_counter() - esm_stage_t0)
                        rate = esm_newly_done / elapsed_s
                        eta_s = (total_seqs - esm_done) / max(rate, 1e-6)
                        _write_extraction_status(
                            status_path, "extracting_esm2", esm_done, geo_done, total_seqs, global_t0, eta_s, device
                        )
                        if esm_done - last_log_done >= 160 or esm_done == total_seqs:
                            last_log_done = esm_done
                            print(
                                f"[extract:ESM2-650M] {esm_done}/{total_seqs} ({100.0 * esm_done / total_seqs:.1f}%) | "
                                f"elapsed={elapsed_s:.1f}s | eta={eta_s:.1f}s",
                                flush=True,
                            )

            del esm_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as hf_esm_err:
            # Optional fallback to fair-esm if installed
            try:
                import esm  # type: ignore
            except Exception:
                raise hf_esm_err

            print(
                f"[extract:ESM2-650M] transformers fallback to fair-esm ({hf_esm_err})...",
                flush=True,
            )
            still_missing = [s for s in unique_seqs if not (esm_dir / f"{s}.pt").is_file()]
            model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            model = model.to(device).eval()
            batch_converter = alphabet.get_batch_converter()
            with torch.no_grad():
                for i in range(0, len(still_missing), 32):
                    chunk = still_missing[i : i + 32]
                    _, _, tokens = batch_converter([(s, s) for s in chunk])
                    tokens = tokens.to(device)
                    out = model(tokens, repr_layers=[33], return_contacts=False)
                    reps = out["representations"][33]
                    for b_idx, seq in enumerate(chunk):
                        emb = reps[b_idx, 1 : 1 + len(seq)].detach().cpu().float()
                        _atomic_torch_save(emb, esm_dir / f"{seq}.pt")
                    esm_done = total_seqs - sum(1 for s in unique_seqs if not (esm_dir / f"{s}.pt").is_file())
                    _write_extraction_status(
                        status_path, "extracting_esm2", esm_done, geo_done, total_seqs, global_t0, 0.0, device
                    )
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Extract ESMFold 5-atom coordinates (facebook/esmfold_v1, [L, 5, 3])
    missing_geo = [
        s for s in unique_seqs
        if (not (geo_dir / f"{s}.tensor").is_file()) or (save_pdbs and not (pdb_dir / f"{s}.pdb").is_file())
    ]
    geo_done = total_seqs - len(missing_geo)
    if missing_geo:
        _write_extraction_status(
            status_path, "downloading_esmfold", esm_done, geo_done, total_seqs, global_t0, 0.0, device
        )
        print(
            f"[extract:ESMFold] Preparing to fold {len(missing_geo)}/{total_seqs} peptides on {device}...",
            flush=True,
        )
        from transformers import EsmForProteinFolding

        resolved_fold = esmfold_model_dir or _download_hf_repo("facebook/esmfold_v1", hf_cache_dir)
        try:
            fold_model = EsmForProteinFolding.from_pretrained(resolved_fold, low_cpu_mem_usage=True)
        except Exception:
            fold_model = EsmForProteinFolding.from_pretrained(resolved_fold, low_cpu_mem_usage=False)
        fold_model = fold_model.to(device).eval()

        is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        if is_cuda and hasattr(fold_model, "esm"):
            fold_model.esm = fold_model.esm.half()
        if hasattr(fold_model, "trunk") and hasattr(fold_model.trunk, "set_chunk_size"):
            fold_model.trunk.set_chunk_size(128)

        by_len_geo: Dict[int, List[str]] = {}
        for s in missing_geo:
            by_len_geo.setdefault(len(s), []).append(s)

        fold_batch_sz = 16 if is_cuda else 4
        geo_stage_t0 = time.perf_counter()
        geo_newly_done = 0
        last_log_geo = geo_done

        with torch.no_grad():
            for seq_len in sorted(by_len_geo.keys()):
                bucket = by_len_geo[seq_len]
                for i in range(0, len(bucket), fold_batch_sz):
                    batch_seqs = bucket[i : i + fold_batch_sz]
                    try:
                        pdb_list = fold_model.infer_pdbs(batch_seqs)
                    except RuntimeError:
                        if is_cuda:
                            torch.cuda.empty_cache()
                        pdb_list = []
                        for single_seq in batch_seqs:
                            pdb_list.extend(fold_model.infer_pdbs([single_seq]))

                    for seq, pdb_str in zip(batch_seqs, pdb_list):
                        coords = parse_pdb_to_5atom(pdb_str, seq)
                        _atomic_torch_save(torch.from_numpy(coords).float(), geo_dir / f"{seq}.tensor")
                        if save_pdbs:
                            pdb_dir = out_root / "pdbs"
                            pdb_dir.mkdir(parents=True, exist_ok=True)
                            (pdb_dir / f"{seq}.pdb").write_text(pdb_str, encoding="utf-8")

                    geo_done += len(batch_seqs)
                    geo_newly_done += len(batch_seqs)
                    elapsed_s = max(1e-3, time.perf_counter() - geo_stage_t0)
                    rate = geo_newly_done / elapsed_s
                    eta_s = (total_seqs - geo_done) / max(rate, 1e-6)
                    _write_extraction_status(
                        status_path, "extracting_esmfold", esm_done, geo_done, total_seqs, global_t0, eta_s, device
                    )
                    if geo_done - last_log_geo >= 160 or geo_done == total_seqs:
                        last_log_geo = geo_done
                        print(
                            f"[extract:ESMFold] {geo_done}/{total_seqs} ({100.0 * geo_done / total_seqs:.1f}%) | "
                            f"elapsed={elapsed_s:.1f}s | eta={eta_s:.1f}s",
                            flush=True,
                        )

        del fold_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_extraction_status(status_path, "completed", esm_done, geo_done, total_seqs, global_t0, 0.0, device)
    print(
        f"[extract:DONE] All {total_seqs} ESM2-650M + ESMFold 5-atom peptide caches ready in {out_root} "
        f"({time.perf_counter() - global_t0:.1f}s).",
        flush=True,
    )


def hydrate_esm_and_3d_tensors(
    sequences: List[str],
    feature_root: Path,
    hydrated_out_path: Path,
    feature_hashes_path: Optional[Path] = None,
    max_len: int = MAX_PEPTIDE_LEN,
) -> Dict[str, Any]:
    """
    Load and validate all `esm_embedding/{seq}.pt` ([L, 1280]) and
    `structure_local/{seq}.tensor` ([L, 5, 3]) from `feature_root`, checks SHA256
    for any sequence present in `feature_hashes.json`, and saves padded float32
    tensors `[N, max_len, 1280]` and `[N, max_len, 5, 3]` to `hydrated_out_path`.
    """
    n_samples = len(sequences)
    esm_padded = torch.zeros((n_samples, max_len, ESM2_DIM), dtype=torch.float32)
    coords_padded = torch.zeros((n_samples, max_len, 5, 3), dtype=torch.float32)

    known_hashes: Dict[str, Dict[str, str]] = {}
    if feature_hashes_path is not None and feature_hashes_path.is_file():
        raw_fh = json.loads(feature_hashes_path.read_text(encoding="utf-8"))
        if isinstance(raw_fh, dict):
            for cohort_dict in raw_fh.values():
                if isinstance(cohort_dict, dict):
                    for seq_k, h_v in cohort_dict.items():
                        if isinstance(h_v, dict):
                            known_hashes[seq_k] = h_v

    hash_verified_count = 0
    esm_dir = feature_root / "esm_embedding"
    geo_dir = feature_root / "structure_local"

    for i, seq in enumerate(sequences):
        L = len(seq)
        ep = esm_dir / f"{seq}.pt"
        gp = geo_dir / f"{seq}.tensor"
        esm_t = load_raw_tensor_safe(ep)
        geo_t = load_raw_tensor_safe(gp)

        if esm_t.shape != (L, ESM2_DIM) or not torch.isfinite(esm_t).all():
            raise ValueError(f"Invalid ESM2 tensor for {seq} at {ep}: shape={tuple(esm_t.shape)}")
        if geo_t.shape != (L, 5, 3) or not torch.isfinite(geo_t).all():
            raise ValueError(f"Invalid 5-atom structure tensor for {seq} at {gp}: shape={tuple(geo_t.shape)}")

        if seq in known_hashes:
            exp_e = known_hashes[seq].get("esm")
            exp_g = known_hashes[seq].get("structure")
            if exp_e and sha256_file(ep) == exp_e and exp_g and sha256_file(gp) == exp_g:
                hash_verified_count += 1

        esm_padded[i, :L] = esm_t
        coords_padded[i, :L] = geo_t

    payload = {
        "sequences": sequences,
        "esm_emb": esm_padded,
        "coords_5atom": coords_padded,
        "resolved_feature_root": _portable_path_str(feature_root),
        "hash_verified_overlap_count": int(hash_verified_count),
    }
    _atomic_torch_save(payload, hydrated_out_path)
    return {
        "hydrated_file": hydrated_out_path.name,
        "resolved_feature_root": _portable_path_str(feature_root),
        "num_hydrated": int(n_samples),
        "hash_verified_overlap_count": int(hash_verified_count),
        "size_mb": round(hydrated_out_path.stat().st_size / (1024 * 1024), 2),
    }


def generate_ideal_l_peptide_5atom_coords(seq: str, seed: int) -> np.ndarray:
    """
    Generate deterministic L-peptide 5-atom coordinates `[L, 5, 3]` (`[N, CA, C, O, R]`)
    for offline dry-run testing using standard backbone bond lengths, right-handed helical
    or hairpin folds, and `R = CA` for Glycine.
    """
    rng = np.random.RandomState(seed)
    L = len(seq)
    coords = np.zeros((L, 5, 3), dtype=np.float32)
    c_count = seq.count("C")

    # Alpha-helix: 100 deg per residue, radius 2.30 A, rise 1.50 A; Hairpin fold-back for C3plus
    turn_rad = math.radians(100.0)
    radius = 2.30
    rise = 1.50

    for i, aa in enumerate(seq):
        theta = i * turn_rad
        if c_count >= 3 and i >= L // 2:
            # Antiparallel disulfide-bridged return strand (~5.2 A away)
            j = L - 1 - i
            ca = np.array(
                [radius * math.cos(theta) + 5.2, radius * math.sin(theta), j * rise],
                dtype=np.float32,
            )
        else:
            ca = np.array(
                [radius * math.cos(theta), radius * math.sin(theta), i * rise],
                dtype=np.float32,
            )
        ca += rng.normal(0.0, 0.02, size=3).astype(np.float32)

        # Local cylindrical basis at residue i
        e_r = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float32)
        e_t = np.array([-math.sin(theta), math.cos(theta), 0.42], dtype=np.float32)
        e_t /= float(np.linalg.norm(e_t) + 1e-8)
        e_b = np.cross(e_t, e_r)
        e_b /= float(np.linalg.norm(e_b) + 1e-8)

        # Tetrahedral N-CA-C geometry (~111.1 deg bond angle: (-u_dir) . v_dir = -0.36)
        u_dir = 0.60 * e_t - 0.80 * e_r
        u_dir /= float(np.linalg.norm(u_dir) + 1e-8)
        v_dir = 0.60 * e_t + 0.80 * e_b
        v_dir /= float(np.linalg.norm(v_dir) + 1e-8)

        n_xyz = ca - 1.46 * u_dir
        c_xyz = ca + 1.52 * v_dir
        o_dir = 0.65 * e_b - 0.76 * e_r
        o_dir /= float(np.linalg.norm(o_dir) + 1e-8)
        o_xyz = c_xyz + 1.23 * o_dir

        if aa == "G":
            r_xyz = ca.copy()
        else:
            sc_len = 1.95 if aa == "C" else (2.45 if aa in "KRWFY" else 2.15)
            # Exact L-amino acid tetrahedral side-chain direction from raw (N, CA, C) vectors
            b_raw = ca - n_xyz
            c_raw = c_xyz - ca
            a_raw = np.cross(b_raw, c_raw)
            r_dir = -0.58273431 * a_raw + 0.56802827 * b_raw - 0.54067466 * c_raw
            r_dir /= float(np.linalg.norm(r_dir) + 1e-8)
            r_xyz = ca + sc_len * r_dir + rng.normal(0.0, 0.02, size=3).astype(np.float32)

        coords[i, 0] = n_xyz
        coords[i, 1] = ca
        coords[i, 2] = c_xyz
        coords[i, 3] = o_xyz
        coords[i, 4] = r_xyz

    return coords


def encode_sequence_tensors(
    sequences: List[str],
    labels: np.ndarray,
    group_ids: np.ndarray,
    aaindex_csv: Path,
    max_len: int = MAX_PEPTIDE_LEN,
) -> Dict[str, Any]:
    """Compute padded physicochemical and sequence feature tensors."""
    n_samples = len(sequences)
    phys_lut = build_physico_lookup()  # [21, 6]
    blosum_lut = build_blosum62_lookup()  # [21, 20]
    aaindex_lut = build_aaindex_summary_lookup(aaindex_csv, n_components=20)  # [21, 20]

    lengths = np.array([len(s) for s in sequences], dtype=np.int64)
    cysteines = np.array([s.count("C") for s in sequences], dtype=np.int64)
    c_bands = [cysteine_band(int(c)) for c in cysteines]

    aa_ids = np.zeros((n_samples, max_len), dtype=np.int64)
    mask = np.zeros((n_samples, max_len), dtype=bool)
    cys_mask = np.zeros((n_samples, max_len), dtype=bool)
    fegs_global = np.zeros((n_samples, 420), dtype=np.float32)

    for i, seq in enumerate(sequences):
        L = len(seq)
        if L > max_len:
            raise ValueError(f"Sequence length {L} exceeds MAX_PEPTIDE_LEN={max_len}: {seq}")
        ids = [AA_TO_ID[ch] for ch in seq]
        aa_ids[i, :L] = ids
        mask[i, :L] = True
        cys_mask[i, :L] = [ch == "C" for ch in seq]
        fegs_global[i] = compute_fegs_composition(seq)

    physico_6d = phys_lut[aa_ids]  # [N, max_len, 6] float32 (0 on pad)
    blosum62 = blosum_lut[aa_ids]  # [N, max_len, 20] float32 (0 on pad)
    aaindex_summary = aaindex_lut[aa_ids]  # [N, max_len, 20] float32 (0 on pad)

    return {
        "sequences": sequences,
        "labels": torch.from_numpy(labels.astype(np.int64)),
        "lengths": torch.from_numpy(lengths),
        "cysteines": torch.from_numpy(cysteines),
        "c_bands": c_bands,
        "group_ids": torch.from_numpy(group_ids.astype(np.int64)),
        "mask": torch.from_numpy(mask),
        "cys_mask": torch.from_numpy(cys_mask),
        "aa_ids": torch.from_numpy(aa_ids),
        "physico_6d": torch.from_numpy(np.ascontiguousarray(physico_6d, dtype=np.float32)),
        "blosum62": torch.from_numpy(np.ascontiguousarray(blosum62, dtype=np.float32)),
        "aaindex_summary": torch.from_numpy(np.ascontiguousarray(aaindex_summary, dtype=np.float32)),
        "fegs_global": torch.from_numpy(np.ascontiguousarray(fegs_global, dtype=np.float32)),
    }


def _download_feature_archive_if_configured(out_root: Path) -> bool:
    """
    Optional fast-path: if `PEPTI_FEATURE_CACHE_URL` is set to a `.tar.gz` / `.tar` archive URL
    containing `esm_embedding/` and `structure_local/`, downloads and extracts it into `out_root`.
    """
    cache_url = (os.environ.get("PEPTI_FEATURE_CACHE_URL") or "").strip()
    if not cache_url:
        return False
    out_root.mkdir(parents=True, exist_ok=True)
    archive_path = out_root / "feature_cache_download.tar.gz"
    try:
        print(f"[cache-download] Downloading feature cache archive from {cache_url} -> {archive_path}...", flush=True)
        urllib.request.urlretrieve(cache_url, str(archive_path))
        subprocess.run(["tar", "-xzf", str(archive_path), "-C", str(out_root)], check=True)
        archive_path.unlink(missing_ok=True)
        return True
    except Exception as exc:
        print(f"[cache-download] Archive download failed ({exc}); falling back to HF model extraction.", flush=True)
        archive_path.unlink(missing_ok=True)
        return False


def run_full_mode(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    extract_if_missing: bool = True,
    require_hydrated: bool = False,
) -> Dict[str, Any]:
    """
    Pre-process all 3,864 peptides in data/raw/merged_data.csv.
    When ESM2-650M (`esm_embedding/*.pt`) and ESMFold (`structure_local/*.tensor`) caches are not
    found in `./Data` or host candidate directories and `extract_if_missing=True`, automatically
    downloads `facebook/esm2_t33_650M_UR50D` and `facebook/esmfold_v1` (via `hf-mirror.com` /
    `huggingface.co`) into `./Data/.hf_cache`, extracts all 3,864 peptide feature caches into
    `./Data/`, and hydrates `./data/processed/peptitox_esm_3d_hydrated.pt`.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_hashes = verify_raw_files(raw_dir)

    df = pd.read_csv(raw_dir / "merged_data.csv")
    sequences = [str(s).strip().upper() for s in df["sequence"].tolist()]
    labels = df["label"].to_numpy(dtype=np.int64)

    n_total = len(sequences)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_total != 3864 or n_pos != 1932 or n_neg != 1932:
        raise ValueError(
            f"Unexpected PeptiTox dataset counts: total={n_total}, pos={n_pos}, neg={n_neg}"
        )

    splits, group_ids = build_both_5fold_splits(
        sequences=sequences,
        labels=labels,
        edit80_json_path=raw_dir / "edit80_split42.json",
    )

    splits_path = processed_dir / "splits_peptitox.json"
    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    tensors = encode_sequence_tensors(
        sequences=sequences,
        labels=labels,
        group_ids=group_ids,
        aaindex_csv=raw_dir / "aaindex1.csv",
        max_len=MAX_PEPTIDE_LEN,
    )
    rep_cases = select_representative_case_indices(
        sequences=sequences,
        labels=labels,
        cysteines=tensors["cysteines"].numpy(),
    )

    hydrated_path = processed_dir / "peptitox_esm_3d_hydrated.pt"
    hydration_info: Optional[Dict[str, Any]] = None
    esm_3d_hydrated = False
    feat_root: Optional[Path] = None
    feat_stats: Dict[str, Any] = {
        "feature_root": None,
        "esm_found": 0,
        "structure_found": 0,
        "total_expected": n_total,
        "complete": False,
        "checked_existing_dirs": [],
    }

    if hydrated_path.is_file():
        try:
            hyd_obj = torch.load(hydrated_path, map_location="cpu", weights_only=False)
            if (
                isinstance(hyd_obj, dict)
                and hyd_obj.get("sequences") == sequences
                and tuple(hyd_obj["esm_emb"].shape) == (n_total, MAX_PEPTIDE_LEN, ESM2_DIM)
                and tuple(hyd_obj["coords_5atom"].shape) == (n_total, MAX_PEPTIDE_LEN, 5, 3)
                and bool(torch.isfinite(hyd_obj["esm_emb"]).all())
                and bool(torch.isfinite(hyd_obj["coords_5atom"]).all())
            ):
                esm_3d_hydrated = True
                hydration_info = {
                    "hydrated_file": hydrated_path.name,
                    "resolved_feature_root": hyd_obj.get("resolved_feature_root"),
                    "num_hydrated": n_total,
                    "size_mb": round(hydrated_path.stat().st_size / (1024 * 1024), 2),
                }
                print(f"[RESUME-SKIP] Valid hydrated ESM2+ESMFold cache found: {hydrated_path.name}", flush=True)
        except Exception:
            esm_3d_hydrated = False

    if not esm_3d_hydrated:
        sibling_hyd = _find_valid_sibling_hydrated_cache(sequences, hydrated_path)
        if sibling_hyd is not None:
            hydrated_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_hyd = hydrated_path.parent / f".tmp_{os.getpid()}_{hydrated_path.name}"
            shutil.copy2(sibling_hyd, tmp_hyd)
            os.replace(tmp_hyd, hydrated_path)
            esm_3d_hydrated = True
            hydration_info = {
                "hydrated_file": hydrated_path.name,
                "resolved_feature_root": _portable_path_str(sibling_hyd.parent),
                "num_hydrated": n_total,
                "size_mb": round(hydrated_path.stat().st_size / (1024 * 1024), 2),
            }
            print(f"[RESUME-SKIP] Reused valid sibling hydrated cache from {sibling_hyd}", flush=True)

    if not esm_3d_hydrated:
        feat_root, feat_stats = resolve_server_feature_root(sequences, allow_dry_run=False)
        if not feat_stats.get("complete", False) and extract_if_missing:
            env_root = os.environ.get("PEPTI_DATA_ROOT")
            if env_root:
                target_root = Path(env_root)
            elif feat_root is not None and os.access(feat_root, os.W_OK):
                target_root = feat_root
            else:
                target_root = SCRIPT_DIR / "Data"

            target_root.mkdir(parents=True, exist_ok=True)
            _download_feature_archive_if_configured(target_root)
            if feat_root is not None and feat_root.resolve() != target_root.resolve():
                for sub_name, ext in (("esm_embedding", ".pt"), ("structure_local", ".tensor")):
                    src_sub = feat_root / sub_name
                    dst_sub = target_root / sub_name
                    if src_sub.is_dir():
                        dst_sub.mkdir(parents=True, exist_ok=True)
                        for p_f in src_sub.glob(f"*{ext}"):
                            dst_f = dst_sub / p_f.name
                            if not dst_f.exists():
                                shutil.copy2(p_f, dst_f)

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            print(
                f"[prepare_data:auto-download] Local ./Data feature cache incomplete "
                f"(esm={feat_stats.get('esm_found', 0)}/{n_total}, "
                f"3d={feat_stats.get('structure_found', 0)}/{n_total}). "
                f"Downloading ESM2-650M & ESMFold models and building ./Data cache on {dev}...",
                flush=True,
            )
            extract_esm2_and_esmfold_if_missing(sequences, target_root, device=dev)
            feat_root, feat_stats = resolve_server_feature_root(sequences, allow_dry_run=False)

        if feat_root is not None and feat_stats.get("complete", False):
            hydration_info = hydrate_esm_and_3d_tensors(
                sequences=sequences,
                feature_root=feat_root,
                hydrated_out_path=hydrated_path,
                feature_hashes_path=raw_dir / "feature_hashes.json",
                max_len=MAX_PEPTIDE_LEN,
            )
            esm_3d_hydrated = True

    if require_hydrated and not esm_3d_hydrated:
        raise FileNotFoundError(
            "ESM2-650M (.pt) and ESMFold 5-atom (.tensor) caches were not found on this host! "
            f"Searched stats: {feat_stats}. Set PEPTI_DATA_ROOT=/path/to/Data or pass --extract-if-missing."
        )

    pt_payload = {
        **tensors,
        "max_len": MAX_PEPTIDE_LEN,
        "esm_dim": ESM2_DIM,
        "splits": splits,
        "representative_cases": rep_cases,
        "raw_sha256": raw_hashes,
        "esm_3d_hydrated": bool(esm_3d_hydrated),
        "hydrated_file": hydrated_path.name if esm_3d_hydrated else None,
        "resolved_feature_root": _portable_path_str(feat_root),
    }
    pt_file = processed_dir / "peptitox_3864.pt"
    torch.save(pt_payload, pt_file)
    pt_sha256 = sha256_file(pt_file)
    pt_size_mb = round(pt_file.stat().st_size / (1024 * 1024), 2)

    manifest = {
        "mode": "full",
        "benchmark": "PeptiTox / ToxIBTL Official Short-Peptide Toxicity Benchmark",
        "max_len": MAX_PEPTIDE_LEN,
        "esm_dim": ESM2_DIM,
        "esm_3d_hydrated": bool(esm_3d_hydrated),
        "hydration_info": hydration_info,
        "host_feature_Probe": feat_stats,
        "raw_sha256": raw_hashes,
        "processed_pt_sha256": pt_sha256,
        "processed_pt_size_mb": pt_size_mb,
        "representative_cases_count": len(rep_cases),
        "datasets": [
            {
                "dataset_name": "peptitox_5fold",
                "file": "peptitox_3864.pt",
                "splits_file": "splits_peptitox.json",
                "split_key": "peptitox_5fold",
                "tensor_compounds": n_total,
                "tensor_proteins": n_total,
                "tensor_interactions": n_total,
                "table1_compounds": 3864,
                "table1_proteins": 3864,
                "table1_active": 1932,
                "table1_inactive": 1932,
                "num_folds": 5,
            },
            {
                "dataset_name": "peptitox_edit80",
                "file": "peptitox_3864.pt",
                "splits_file": "splits_peptitox.json",
                "split_key": "peptitox_edit80",
                "tensor_compounds": n_total,
                "tensor_proteins": n_total,
                "tensor_interactions": n_total,
                "table1_compounds": 3864,
                "table1_proteins": 3864,
                "table1_active": 1932,
                "table1_inactive": 1932,
                "num_clusters": 3138,
                "num_folds": 5,
            },
        ],
    }
    manifest_path = processed_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[prepare_data:full] SUCCESS | peptides={n_total} (toxic={n_pos}, nontoxic={n_neg}) | "
        f"saved {pt_file.name} ({pt_size_mb:.2f} MB, sha256={pt_sha256[:16]}...) | "
        f"esm_3d_hydrated={esm_3d_hydrated}"
    )
    return manifest


def run_dry_run_mode(
    raw_dir: Path = DEFAULT_RAW_DIR,
    dry_run_dir: Path = DEFAULT_DRY_RUN_DIR,
) -> Dict[str, Any]:
    """
    Generate an isolated 40-peptide dry-run dataset (20 positive and 20 negative sequences from
    `merged_data.csv` covering all three cysteine strata across 5 balanced folds) inside
    `dry_run_dir` without modifying `./data/processed/`.
    """
    resolved_dry = dry_run_dir.resolve()
    resolved_proc = DEFAULT_PROCESSED_DIR.resolve()
    if resolved_dry == resolved_proc or resolved_proc in resolved_dry.parents:
        raise ValueError("Dry-run directory must not overlap with `./data/processed/`.")

    if dry_run_dir.exists():
        shutil.rmtree(dry_run_dir)
    proc_dir = dry_run_dir / "processed"
    feat_esm_dir = dry_run_dir / "features" / "esm_embedding"
    feat_geo_dir = dry_run_dir / "features" / "structure_local"
    proc_dir.mkdir(parents=True, exist_ok=True)
    feat_esm_dir.mkdir(parents=True, exist_ok=True)
    feat_geo_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_dir / "merged_data.csv")
    df["c_band"] = df["sequence"].map(lambda s: cysteine_band(str(s).count("C")))
    df["has_G"] = df["sequence"].map(lambda s: "G" in str(s))

    # Deterministically pick 20 toxic + 20 non-toxic covering C0 (8+8), C1_2 (6+6), C3plus (6+6) and Glycine
    chosen_indices: List[int] = []
    quotas = [("C0", 8), ("C1_2", 6), ("C3plus", 6)]
    for lbl in [1, 0]:
        for band, quota in quotas:
            sub = df[(df["label"] == lbl) & (df["c_band"] == band)].sort_values(
                by=["has_G", "sequence"], ascending=[False, True]
            )
            chosen_indices.extend(sub.index[:quota].tolist())

    sub_df = df.loc[chosen_indices].reset_index(drop=True)
    sequences = [str(s).strip().upper() for s in sub_df["sequence"].tolist()]
    labels = sub_df["label"].to_numpy(dtype=np.int64)
    n_dry = len(sequences)
    if n_dry != 40 or int((labels == 1).sum()) != 20 or int((labels == 0).sum()) != 20:
        raise RuntimeError("Dry-run subset selection failed to produce 20 pos + 20 neg!")

    group_ids = np.arange(n_dry, dtype=np.int64)
    tensors = encode_sequence_tensors(
        sequences=sequences,
        labels=labels,
        group_ids=group_ids,
        aaindex_csv=raw_dir / "aaindex1.csv",
        max_len=MAX_PEPTIDE_LEN,
    )

    esm_padded = torch.zeros((n_dry, MAX_PEPTIDE_LEN, ESM2_DIM), dtype=torch.float32)
    coords_padded = torch.zeros((n_dry, MAX_PEPTIDE_LEN, 5, 3), dtype=torch.float32)

    for i, seq in enumerate(sequences):
        L = len(seq)
        rng = np.random.RandomState(1000 + i * 37)
        esm_arr = rng.normal(0.0, 0.45, size=(L, ESM2_DIM)).astype(np.float32)
        for pos, ch in enumerate(seq):
            aa_idx = AA_TO_ID[ch] - 1
            esm_arr[pos, aa_idx * 16 : (aa_idx + 1) * 16] += 0.50
            if int(labels[i]) == 1 and ch in "CKRWF":
                esm_arr[pos, :32] += 0.35
        geo_arr = generate_ideal_l_peptide_5atom_coords(seq, seed=2000 + i * 53)

        esm_t = torch.from_numpy(esm_arr)
        geo_t = torch.from_numpy(geo_arr)
        torch.save(esm_t, feat_esm_dir / f"{seq}.pt")
        torch.save(geo_t, feat_geo_dir / f"{seq}.tensor")
        esm_padded[i, :L] = esm_t
        coords_padded[i, :L] = geo_t

    # Build 5 balanced folds (train=24, val=8, test=8)
    outer_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    dry_folds: List[Dict[str, Any]] = []
    idx_arr = np.arange(n_dry, dtype=np.int64)
    for fold_idx, (tr_val_idx, test_idx) in enumerate(outer_skf.split(idx_arr, labels), start=1):
        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42 + fold_idx)
        tr_sub, val_sub = next(inner_skf.split(tr_val_idx, labels[tr_val_idx]))
        tr_list = np.sort(tr_val_idx[tr_sub]).tolist()
        va_list = np.sort(tr_val_idx[val_sub]).tolist()
        te_list = np.sort(test_idx).tolist()
        dry_folds.append(
            {
                "fold": fold_idx,
                "train": tr_list,
                "val": va_list,
                "validation": va_list,
                "test": te_list,
            }
        )

    splits = {
        "peptitox_5fold": {
            "protocol": "Dry-run 5-fold stratified split (N=40)",
            "total_samples": n_dry,
            "num_folds": 5,
            "folds": dry_folds,
        },
        "peptitox_edit80": {
            "protocol": "Dry-run 5-fold homology split (N=40)",
            "total_samples": n_dry,
            "num_clusters": n_dry,
            "num_folds": 5,
            "folds": dry_folds,
        },
        "peptitox_edit50": {
            "protocol": "Dry-run 5-fold remote-homology split (N=40)",
            "total_samples": n_dry,
            "num_clusters": n_dry,
            "num_folds": 5,
            "group_ids": group_ids.tolist(),
            "folds": dry_folds,
        },
    }
    (proc_dir / "splits_peptitox.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    hydrated_path = proc_dir / "peptitox_esm_3d_hydrated.pt"
    torch.save(
        {
            "sequences": sequences,
            "esm_emb": esm_padded,
            "coords_5atom": coords_padded,
            "resolved_feature_root": _portable_path_str(dry_run_dir / "features"),
            "hash_verified_overlap_count": 0,
        },
        hydrated_path,
    )

    rep_cases = [
        {
            "row_id": int(i),
            "sequence": sequences[i],
            "label": int(labels[i]),
            "length": int(len(sequences[i])),
            "cysteine_count": int(tensors["cysteines"][i].item()),
            "cysteine_band": tensors["c_bands"][i],
        }
        for i in range(min(6, n_dry))
    ]

    pt_file = proc_dir / "peptitox_3864.pt"
    torch.save(
        {
            **tensors,
            "esm_emb": esm_padded,
            "coords_5atom": coords_padded,
            "max_len": MAX_PEPTIDE_LEN,
            "esm_dim": ESM2_DIM,
            "splits": splits,
            "representative_cases": rep_cases,
            "esm_3d_hydrated": True,
            "hydrated_file": hydrated_path.name,
            "resolved_feature_root": _portable_path_str(dry_run_dir / "features"),
        },
        pt_file,
    )

    manifest = {
        "mode": "dry-run",
        "max_len": MAX_PEPTIDE_LEN,
        "esm_dim": ESM2_DIM,
        "esm_3d_hydrated": True,
        "datasets": [
            {
                "dataset_name": "peptitox_5fold",
                "file": "peptitox_3864.pt",
                "splits_file": "splits_peptitox.json",
                "split_key": "peptitox_5fold",
                "tensor_compounds": n_dry,
                "tensor_proteins": n_dry,
                "tensor_interactions": n_dry,
            },
            {
                "dataset_name": "peptitox_edit80",
                "file": "peptitox_3864.pt",
                "splits_file": "splits_peptitox.json",
                "split_key": "peptitox_edit80",
                "tensor_compounds": n_dry,
                "tensor_proteins": n_dry,
                "tensor_interactions": n_dry,
            },
        ],
    }
    (proc_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[prepare_data:dry-run] SUCCESS | isolated dir={dry_run_dir} | peptides={n_dry} (20 pos + 20 neg)"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare peptide toxicity datasets and features for TopoTox.")
    parser.add_argument(
        "--mode",
        choices=["full", "dry-run"],
        default="full",
        help="Execution mode: 'full' (all 3,864 peptides) or 'dry-run' (40-peptide test subset).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Target base data directory (used in dry-run mode, defaults to ./data_dry_run).",
    )
    parser.add_argument(
        "--extract-if-missing",
        action="store_true",
        help="Extract ESM2-650M and ESMFold 5-atom caches via HuggingFace transformers if missing on a fresh GPU server.",
    )
    parser.add_argument(
        "--no-auto-extract",
        action="store_true",
        help="Explicitly disable automatic ESM2/ESMFold extraction when host caches are absent.",
    )
    parser.add_argument(
        "--require-hydrated",
        action="store_true",
        help="Raise an error in full mode if ESM2/ESMFold host feature caches are not yet hydrated.",
    )
    parser.add_argument(
        "--download-local",
        action="store_true",
        help="Verify pre-downloaded raw benchmark files in data/raw/ and pre-process data/processed/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "dry-run":
        target_dry = Path(args.data_dir) if args.data_dir else DEFAULT_DRY_RUN_DIR
        if not target_dry.is_absolute():
            target_dry = (Path.cwd() / target_dry).resolve()
        run_dry_run_mode(raw_dir=DEFAULT_RAW_DIR, dry_run_dir=target_dry)
    else:
        if args.data_dir:
            base = Path(args.data_dir)
            if not base.is_absolute():
                base = (Path.cwd() / base).resolve()
            raw_d = base / "raw" if (base / "raw").is_dir() else DEFAULT_RAW_DIR
            proc_d = base / "processed"
        else:
            raw_d = DEFAULT_RAW_DIR
            proc_d = DEFAULT_PROCESSED_DIR
        auto_extract = bool(args.extract_if_missing or not args.no_auto_extract)
        run_full_mode(
            raw_dir=raw_d,
            processed_dir=proc_d,
            extract_if_missing=auto_extract,
            require_hydrated=args.require_hydrated,
        )


if __name__ == "__main__":
    main()
