#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end experiment runner for TopoTox.

Coordinates feature hydration, 5-fold cross-validation across stratified, <80% ID,
and <50% ID splits, architectural ablations, training-recipe controls, external and
temporal blind evaluations, ESMFold refolded mutagenesis, and result bundling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from dataset import PeptiToxDataset, load_benchmark_bundle, make_collate_fn
from model import build_model
from prepare_data import (
    AA_TO_ID,
    ESM2_DIM,
    MAX_PEPTIDE_LEN,
    encode_sequence_tensors,
    extract_esm2_and_esmfold_if_missing,
    generate_ideal_l_peptide_5atom_coords,
    load_raw_tensor_safe,
    reuse_sibling_named_feature_cache,
    run_dry_run_mode,
    run_full_mode,
)
from test import run_evaluation_and_summary
from train import (
    calculate_metrics,
    extract_toxinpred3_features,
    run_cv_experiment,
    run_toxinpred3_et_cv,
)

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "data" / "raw"

SEEDS_FULL = [42, 123, 2026]
SEEDS_DRY = [42]

CASE_A_SEQ = "KIKWLKAMKSIAKFIAKKQMKKHLGGE"        # row 1377 (linear amphipathic helix, 0 Cys, +8)
CASE_1_SEQ = "VYGMLFKFLAKKVAKKLISHVAKKQLQ"        # row 3380 (linear amphipathic helix, 0 Cys, +6)
CASE_C_SEQ = "AACKAACKKGAKLILKAAAPLASQVCGPACNAALA"  # row 3712 (two-disulfide venom peptide, 4 Cys)

CANONICAL_NEURAL_BASELINES = [
    "PeptiTox",
    "ToxMamba",
    "StrucToxNet",
    "GAT",
    "GraphSAGE",
    "ChebConv",
    "GCN",
    "ToxMSRC",
    "CAPTP",
    "ToxIBTL",
]

ALL_EXTERNAL_MODELS: List[Tuple[str, str, Optional[str], str]] = [
    ("full_model", "TopoTox", "full_model", "TopoTox (Ours)"),
    ("topomamba_bce_only", "TopoTox", "full_model", "TopoTox (BCE-Only)"),
    ("PeptiTox", "PeptiTox", None, "PeptiTox"),
    ("PeptiTox_platt", "PeptiTox", None, "PeptiTox (+Platt)"),
    ("ToxMamba", "ToxMamba", None, "ToxMamba"),
    ("ToxMamba_platt", "ToxMamba", None, "ToxMamba (+Platt)"),
    ("StrucToxNet", "StrucToxNet", None, "StrucToxNet"),
    ("GAT", "GAT", None, "GAT"),
    ("GraphSAGE", "GraphSAGE", None, "GraphSAGE"),
    ("ChebConv", "ChebConv", None, "ChebConv"),
    ("GCN", "GCN", None, "GCN"),
    ("ToxMSRC", "ToxMSRC", None, "ToxMSRC"),
    ("CAPTP", "CAPTP", None, "CAPTP"),
    ("ToxinPred3_ET", "ToxinPred3_ET", None, "ToxinPred3_ET"),
    ("ToxIBTL", "ToxIBTL", None, "ToxIBTL"),
]


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _synthetic_esm_and_coords(
    seq: str, label_hint: int = 1, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    L = len(seq)
    h_seed = int(hashlib.sha256(f"{seed}:{seq}".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    rng = np.random.RandomState(h_seed)
    esm_arr = rng.normal(0.0, 0.45, size=(L, ESM2_DIM)).astype(np.float32)
    for pos, ch in enumerate(seq):
        aa_idx = AA_TO_ID[ch] - 1
        esm_arr[pos, aa_idx * 16 : (aa_idx + 1) * 16] += 0.50
        if label_hint == 1 and ch in "CKRWF":
            esm_arr[pos, :32] += 0.30
    coords = generate_ideal_l_peptide_5atom_coords(seq, seed=h_seed + 17)

    aa3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    pdb_lines = []
    atom_id = 1
    for i, ch in enumerate(seq):
        resn = aa3[ch]
        for a_i, aname in enumerate(["N", "CA", "C", "O"]):
            x, y, z = coords[i, a_i]
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} {resn:3s} A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 85.00           {aname[0]}"
            )
            atom_id += 1
    pdb_lines.append("END")
    return torch.from_numpy(esm_arr), torch.from_numpy(coords), "\n".join(pdb_lines) + "\n"


def _build_external_tensor_bundle(
    csv_path: Path,
    out_pt_path: Path,
    feature_root: Path,
    aaindex_csv: Path,
    mode: str = "full",
) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    if mode == "dry-run":
        df = pd.concat([df[df["label"] == 1].head(8), df[df["label"] == 0].head(8)], ignore_index=True)

    seqs = [str(s).strip().upper() for s in df["sequence"].tolist()]
    labels = df["label"].to_numpy(dtype=np.int64)
    n_tot = len(seqs)

    # Check local cache and sibling processed external bundles in full mode
    cand_pts = [out_pt_path]
    if mode == "full" and SCRIPT_DIR.parent.is_dir():
        for sib in sorted(SCRIPT_DIR.parent.iterdir()):
            if sib.is_dir() and sib.resolve() != SCRIPT_DIR.resolve():
                sp = sib / "data" / "processed" / out_pt_path.name
                if sp.is_file():
                    cand_pts.append(sp)

    for cand in cand_pts:
        if cand.is_file():
            try:
                cached = torch.load(cand, map_location="cpu", weights_only=False)
                if cached.get("sequences") == seqs and cached.get("mode") == mode:
                    print(f"[RESUME-SKIP] Reused external tensor bundle: {cand} (N={n_tot})", flush=True)
                    return cached
            except Exception:
                pass

    tensors = encode_sequence_tensors(
        sequences=seqs,
        labels=labels,
        group_ids=np.arange(n_tot, dtype=np.int64),
        aaindex_csv=aaindex_csv,
        max_len=MAX_PEPTIDE_LEN,
    )
    esm_padded = torch.zeros((n_tot, MAX_PEPTIDE_LEN, ESM2_DIM), dtype=torch.float32)
    coords_padded = torch.zeros((n_tot, MAX_PEPTIDE_LEN, 5, 3), dtype=torch.float32)

    if mode == "dry-run":
        for i, seq in enumerate(seqs):
            e_t, c_t, _ = _synthetic_esm_and_coords(seq, label_hint=int(labels[i]), seed=777)
            L = len(seq)
            esm_padded[i, :L] = e_t
            coords_padded[i, :L] = c_t
    else:
        esm_dir = feature_root / "esm_embedding"
        geo_dir = feature_root / "structure_local"
        for i, seq in enumerate(seqs):
            L = len(seq)
            e_t = load_raw_tensor_safe(esm_dir / f"{seq}.pt")
            c_t = load_raw_tensor_safe(geo_dir / f"{seq}.tensor")
            if e_t.shape != (L, ESM2_DIM) or not torch.isfinite(e_t).all():
                raise ValueError(f"Invalid external ESM2 tensor for {seq}: {tuple(e_t.shape)}")
            if c_t.shape != (L, 5, 3) or not torch.isfinite(c_t).all():
                raise ValueError(f"Invalid external 5-atom tensor for {seq}: {tuple(c_t.shape)}")
            esm_padded[i, :L] = e_t
            coords_padded[i, :L] = c_t

    meta_cols = {
        col: df[col].tolist()
        for col in ("max_train_identity", "in_tp3_test", "accession", "date_created", "source", "organism")
        if col in df.columns
    }
    bundle = {
        **tensors,
        "esm_emb": esm_padded,
        "coords_5atom": coords_padded,
        "max_len": MAX_PEPTIDE_LEN,
        "esm_dim": ESM2_DIM,
        "mode": mode,
        "meta": meta_cols,
    }
    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt_path.parent / f".tmp_{os.getpid()}_{out_pt_path.name}"
    torch.save(bundle, tmp_pt)
    os.replace(tmp_pt, out_pt_path)
    print(f"[EXT-BUNDLE] Built {out_pt_path.name} (N={n_tot}, pos={int(labels.sum())}, neg={int((labels==0).sum())})", flush=True)
    return bundle


def stage0_prepare_all_data(mode: str, data_dir: Path, device_str: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n" + "=" * 78)
    print(f"[STAGE 0] Data Hydration & Sibling Cache Reuse (mode={mode})")
    print("=" * 78, flush=True)

    if mode == "dry-run":
        run_dry_run_mode(raw_dir=RAW_DIR, dry_run_dir=data_dir)
        ext_feat_root = data_dir / "external_features"
    else:
        run_full_mode(
            raw_dir=RAW_DIR,
            processed_dir=data_dir / "processed",
            extract_if_missing=True,
            require_hydrated=True,
        )
        ext_feat_root = SCRIPT_DIR / "Data_external"
        df_tp3 = pd.read_csv(RAW_DIR / "external_toxinpred3_test.csv")
        df_up = pd.read_csv(RAW_DIR / "external_uniprot_temporal.csv")
        unique_ext = list(dict.fromkeys(
            [str(s).strip().upper() for s in df_tp3["sequence"].tolist()]
            + [str(s).strip().upper() for s in df_up["sequence"].tolist()]
        ))
        reuse_sibling_named_feature_cache("Data_external", ext_feat_root, sequences=unique_ext, include_pdbs=False)
        extract_esm2_and_esmfold_if_missing(unique_ext, ext_feat_root, device=device_str, save_pdbs=False)

    ext_tp3 = _build_external_tensor_bundle(
        csv_path=RAW_DIR / "external_toxinpred3_test.csv",
        out_pt_path=data_dir / "processed" / "external_toxinpred3.pt",
        feature_root=ext_feat_root,
        aaindex_csv=RAW_DIR / "aaindex1.csv",
        mode=mode,
    )
    ext_up = _build_external_tensor_bundle(
        csv_path=RAW_DIR / "external_uniprot_temporal.csv",
        out_pt_path=data_dir / "processed" / "external_uniprot_temporal.pt",
        feature_root=ext_feat_root,
        aaindex_csv=RAW_DIR / "aaindex1.csv",
        mode=mode,
    )
    return ext_tp3, ext_up


def stage1_main_benchmarks(
    mode: str,
    seeds: List[int],
    data_dir: Path,
    results_dir: Path,
    ckpt_dir: Path,
    device_str: str,
    use_amp: bool,
) -> None:
    print("\n" + "=" * 78)
    print(f"[STAGE 1] All 12 Models Across 3 CV Benchmarks (5-Fold, <80%, <50% | mode={mode}, seeds={seeds})")
    print("=" * 78, flush=True)

    datasets = ["peptitox_5fold", "peptitox_edit80", "peptitox_edit50"]
    for dataset_name in datasets:
        save_5f = dataset_name == "peptitox_5fold"
        for seed in seeds:
            # Proposed TopoTox (BCE + matched ranking + inner-val L2-Platt)
            run_cv_experiment(
                dataset_name=dataset_name,
                model_name="TopoTox",
                ablation_name="full_model",
                seed=seed,
                mode=mode,
                data_dir=data_dir,
                results_dir=results_dir,
                ckpt_dir=ckpt_dir,
                device_str=device_str,
                use_amp=use_amp,
                use_ranking_override=True,
                use_platt_override=(mode == "full"),
                save_fold_checkpoints=True,
            )
            # Neural baselines (standard BCE)
            for bname in CANONICAL_NEURAL_BASELINES:
                run_cv_experiment(
                    dataset_name=dataset_name,
                    model_name=bname,
                    ablation_name=None,
                    seed=seed,
                    mode=mode,
                    data_dir=data_dir,
                    results_dir=results_dir,
                    ckpt_dir=ckpt_dir,
                    device_str=device_str,
                    use_amp=use_amp,
                    use_ranking_override=False,
                    use_platt_override=False,
                    save_fold_checkpoints=save_5f,
                )
            # ToxinPred 3.0 ExtraTrees baseline (443-D sequence/physicochemical features)
            run_toxinpred3_et_cv(
                dataset_name=dataset_name,
                seed=seed,
                mode=mode,
                data_dir=data_dir,
                results_dir=results_dir,
                ckpt_dir=ckpt_dir,
                save_fold_checkpoints=save_5f,
            )


def stage2_ablations_and_recipe_controls(
    mode: str,
    seeds: List[int],
    data_dir: Path,
    results_dir: Path,
    ckpt_dir: Path,
    device_str: str,
    use_amp: bool,
) -> None:
    print("\n" + "=" * 78)
    print(f"[STAGE 2] 12-Config Architectural Ablations & Symmetric Recipe Controls (mode={mode}, seeds={seeds})")
    print("=" * 78, flush=True)

    all_nonfull_ablations = [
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
    core_edit80_ablations = [
        "wo_module1",
        "wo_module2",
        "wo_module3",
        "abl_no_dipole_scan",
        "abl_no_horizon_geodt",
        "abl_seq_only",
    ]

    # In dry-run, run representative subset to keep local verification fast (<3 min)
    abl_5f = all_nonfull_ablations[:4] + ["abl_no_mamba"] if mode == "dry-run" else all_nonfull_ablations
    abl_80 = core_edit80_ablations[:2] if mode == "dry-run" else core_edit80_ablations

    for seed in seeds:
        for abl in abl_5f:
            run_cv_experiment(
                dataset_name="peptitox_5fold",
                model_name="TopoTox",
                ablation_name=abl,
                seed=seed,
                mode=mode,
                data_dir=data_dir,
                results_dir=results_dir,
                ckpt_dir=ckpt_dir,
                device_str=device_str,
                use_amp=use_amp,
                use_ranking_override=True,
                use_platt_override=(mode == "full"),
                save_fold_checkpoints=False,
            )
        for abl in abl_80:
            run_cv_experiment(
                dataset_name="peptitox_edit80",
                model_name="TopoTox",
                ablation_name=abl,
                seed=seed,
                mode=mode,
                data_dir=data_dir,
                results_dir=results_dir,
                ckpt_dir=ckpt_dir,
                device_str=device_str,
                use_amp=use_amp,
                use_ranking_override=True,
                use_platt_override=(mode == "full"),
                save_fold_checkpoints=False,
            )

    # Symmetric Recipe & Calibration Controls
    recipe_specs = [
        ("topomamba_bce_only", "TopoTox", "full_model", "TopoTox (BCE-Only)", False, False, True),
        ("topomamba_bce_platt", "TopoTox", "full_model", "TopoTox (BCE+Platt)", False, True, False),
        ("topomamba_rank_no_platt", "TopoTox", "full_model", "TopoTox (+Rank, No Platt)", True, False, False),
        ("PeptiTox_platt", "PeptiTox", None, "PeptiTox (+Platt)", False, True, True),
        ("ToxMamba_platt", "ToxMamba", None, "ToxMamba (+Platt)", False, True, True),
        ("StrucToxNet_platt", "StrucToxNet", None, "StrucToxNet (+Platt)", False, True, False),
        ("GAT_platt", "GAT", None, "GAT (+Platt)", False, True, False),
    ]
    for ds_name in ("peptitox_5fold", "peptitox_edit80", "peptitox_edit50"):
        specs_ds = (
            [s for s in recipe_specs if s[0] in ("topomamba_bce_only", "PeptiTox_platt", "ToxMamba_platt")]
            if ds_name == "peptitox_edit50"
            else recipe_specs
        )
        for seed in seeds:
            for vid, mname, abl, dname, u_rank, u_platt, save_5f in specs_ds:
                run_cv_experiment(
                    dataset_name=ds_name,
                    model_name=mname,
                    ablation_name=abl,
                    seed=seed,
                    mode=mode,
                    data_dir=data_dir,
                    results_dir=results_dir,
                    ckpt_dir=ckpt_dir,
                    device_str=device_str,
                    use_amp=use_amp,
                    use_ranking_override=u_rank,
                    use_platt_override=u_platt,
                    variant_id_override=vid,
                    display_name_override=dname,
                    save_fold_checkpoints=(save_5f and ds_name == "peptitox_5fold"),
                )


@torch.no_grad()
def _predict_neural_5fold_ensemble(
    ckpt_path: Path,
    model_name: str,
    ablation_name: Optional[str],
    ext_bundle: Dict[str, Any],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fold_sds = ck["fold_state_dicts"]
    n_ext = len(ext_bundle["sequences"])
    loader = DataLoader(
        PeptiToxDataset(ext_bundle, np.arange(n_ext, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(ext_bundle),
    )

    fold_probs = []
    for f_idx in sorted(fold_sds.keys()):
        model = build_model(model_name, ablation_name).to(device)
        model.load_state_dict(fold_sds[f_idx], strict=True)
        model.eval()
        ps = []
        for raw_b in loader:
            b = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in raw_b.items()}
            logits = model(b).float()
            ps.append(torch.sigmoid(logits).cpu().numpy())
        fold_probs.append(np.concatenate(ps, axis=0))
    return np.mean(np.stack(fold_probs, axis=0), axis=0).astype(np.float64)


def _predict_et_5fold_ensemble(pkl_path: Path, ext_bundle: Dict[str, Any]) -> np.ndarray:
    with open(pkl_path, "rb") as fh:
        obj = pickle.load(fh)
    X_ext = extract_toxinpred3_features(ext_bundle)
    fold_models = obj["fold_models"]
    ps = [fold_models[f_idx].predict_proba(X_ext)[:, 1] for f_idx in sorted(fold_models.keys())]
    return np.mean(np.stack(ps, axis=0), axis=0).astype(np.float64)


def _paired_bootstrap_delta(
    y_true: np.ndarray,
    p_ref: np.ndarray,
    p_base: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    n = len(y_true)
    if n < 4 or len(np.unique(y_true)) < 2:
        return {"n": int(n), "valid": False}

    m_ref = calculate_metrics(y_true, p_ref)
    m_base = calculate_metrics(y_true, p_base)
    deltas = {k: [] for k in ("MCC", "AUROC", "AUPRC")}

    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        mr = calculate_metrics(yt, p_ref[idx])
        mb = calculate_metrics(yt, p_base[idx])
        for k in deltas:
            deltas[k].append(mr[k] - mb[k])

    out: Dict[str, Any] = {"n": int(n), "valid": True}
    for k in ("MCC", "AUROC", "AUPRC"):
        arr = np.asarray(deltas[k], dtype=np.float64)
        obs = float(m_ref[k] - m_base[k])
        if len(arr) >= 20:
            lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
            p_pos = float(np.mean(arr <= 0.0))
            p_neg = float(np.mean(arr >= 0.0))
            p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        else:
            lo, hi, p_two = obs, obs, 1.0
        out[k] = {
            "delta": round(obs, 5),
            "ci95_lo": round(lo, 5),
            "ci95_hi": round(hi, 5),
            "p_value": round(p_two, 5),
        }
    return out


def _external_strata_masks(cohort_name: str, ext_bundle: Dict[str, Any]) -> Dict[str, np.ndarray]:
    seqs = ext_bundle["sequences"]
    n = len(seqs)
    cys = ext_bundle["cysteines"].cpu().numpy().astype(np.int64)
    meta = ext_bundle.get("meta", {})
    max_id = np.asarray(meta.get("max_train_identity", [0.0] * n), dtype=np.float64)
    poly_c0 = np.array([(s.count("C") == 0) and (sum(s.count(ch) for ch in "KRH") >= 6) for s in seqs], dtype=bool)

    masks: Dict[str, np.ndarray] = {
        "All": np.ones(n, dtype=bool),
        "lt80_ID": max_id < 0.80,
        "lt50_ID": max_id < 0.50,
        "lt40_ID": max_id < 0.40,
        "C0": cys == 0,
        "C0_PolyCat": poly_c0,
        "C3plus": cys >= 3,
    }
    if cohort_name == "uniprot_temporal" and "in_tp3_test" in meta:
        in_tp3 = np.asarray(meta["in_tp3_test"], dtype=np.int64)
        masks["Exclusive_no_TP3"] = in_tp3 == 0
    return masks


def stage3_external_blind_evaluation(
    mode: str,
    seeds: List[int],
    ext_bundles: Dict[str, Dict[str, Any]],
    results_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"[STAGE 3] Independent External Blind Evaluation (mode={mode}, seeds={seeds})")
    print("=" * 78, flush=True)

    ext_oof_dir = results_dir / "oof_external"
    ext_oof_dir.mkdir(parents=True, exist_ok=True)
    n_boot = 100 if mode == "dry-run" else 1000
    summary: Dict[str, Any] = {"mode": mode, "seeds": seeds, "n_bootstrap": n_boot, "cohorts": {}}

    for cohort_name, bundle in ext_bundles.items():
        y_true = bundle["labels"].cpu().numpy().astype(np.int64)
        strata = _external_strata_masks(cohort_name, bundle)
        cohort_out: Dict[str, Any] = {
            "total_samples": int(len(y_true)),
            "n_pos": int(y_true.sum()),
            "n_neg": int((y_true == 0).sum()),
            "strata_counts": {
                k: {"n": int(m.sum()), "pos": int(y_true[m].sum()), "neg": int((y_true[m] == 0).sum())}
                for k, m in strata.items()
            },
            "models": {},
            "bootstrap_vs_topomamba": {},
        }
        pooled_probs: Dict[str, np.ndarray] = {}

        for vid, mname, abl, dname in ALL_EXTERNAL_MODELS:
            seed_probs_list: List[np.ndarray] = []
            per_seed_strata: Dict[str, List[Dict[str, float]]] = {sk: [] for sk in strata}

            for seed in seeds:
                exp_id = f"peptitox_5fold__{vid}__seed{seed}"
                if vid == "ToxinPred3_ET":
                    probs = _predict_et_5fold_ensemble(ckpt_dir / f"folds__{exp_id}.pkl", bundle)
                else:
                    probs = _predict_neural_5fold_ensemble(ckpt_dir / f"folds__{exp_id}.pth", mname, abl, bundle, device=device)

                seed_probs_list.append(probs)
                for sk, sm in strata.items():
                    if int(sm.sum()) >= 2:
                        per_seed_strata[sk].append(calculate_metrics(y_true[sm], probs[sm], threshold=0.5))

            mean_probs = np.mean(np.stack(seed_probs_list, axis=0), axis=0)
            pooled_probs[vid] = mean_probs
            np.savez_compressed(
                ext_oof_dir / f"{cohort_name}__{vid}.npz",
                probs=mean_probs,
                per_seed_probs=np.stack(seed_probs_list, axis=0),
                labels=y_true,
                sequences=np.asarray(bundle["sequences"], dtype=object),
            )

            metric_keys = ["Sensitivity", "Specificity", "FDR", "Accuracy", "F1", "MCC", "AUROC", "AUPRC", "Brier", "ECE", "FPR"]
            strata_summary: Dict[str, Any] = {}
            for sk, sm in strata.items():
                if not per_seed_strata[sk]:
                    continue
                ms = per_seed_strata[sk]
                strata_summary[sk] = {
                    "n": int(sm.sum()),
                    "seed_mean": {k: round(float(np.mean([r[k] for r in ms])), 5) for k in metric_keys},
                    "seed_std": {
                        k: round(float(np.std([r[k] for r in ms], ddof=1)) if len(ms) > 1 else 0.0, 5)
                        for k in metric_keys
                    },
                    "ensemble_15model": {
                        k: round(float(v), 5)
                        for k, v in calculate_metrics(y_true[sm], mean_probs[sm], threshold=0.5).items()
                        if k in metric_keys
                    },
                }

            cohort_out["models"][vid] = {"display_name": dname, "strata": strata_summary}
            all_m = strata_summary["All"]["seed_mean"]
            lt40_m = strata_summary.get("lt40_ID", {}).get("seed_mean", {})
            print(
                f"  [{cohort_name:19s}] {dname:22s} | All MCC={all_m['MCC']:.4f} AUROC={all_m['AUROC']:.4f} "
                f"AUPRC={all_m['AUPRC']:.4f} | <40% MCC={lt40_m.get('MCC', float('nan')):.4f} AUROC={lt40_m.get('AUROC', float('nan')):.4f}",
                flush=True,
            )

        ref_p = pooled_probs["full_model"]
        for vid, _, _, _ in ALL_EXTERNAL_MODELS:
            if vid == "full_model":
                continue
            b_res = {}
            for sk in ("All", "lt80_ID", "lt50_ID", "lt40_ID", "C0", "C0_PolyCat"):
                if sk in strata and int(strata[sk].sum()) >= 4:
                    sm = strata[sk]
                    b_res[sk] = _paired_bootstrap_delta(y_true[sm], ref_p[sm], pooled_probs[vid][sm], n_boot=n_boot)
            cohort_out["bootstrap_vs_topomamba"][vid] = b_res

        summary["cohorts"][cohort_name] = cohort_out

    _atomic_json(results_dir / "external_eval_summary.json", summary)
    return summary


# ESM2-650M + ESMFold refolded in silico mutagenesis

def _kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    if P.shape != Q.shape or len(P) < 3:
        return 0.0
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))


def _geometric_dipole_opposition_deg(seq: str, coords_5atom: np.ndarray) -> float:
    ca = coords_5atom[:, 1, :].astype(np.float64)
    sc = coords_5atom[:, 4, :].astype(np.float64)
    ca_c = ca - ca.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(ca_c, full_matrices=False)
    axis = vt[0]
    axis /= np.linalg.norm(axis) + 1e-12

    v_hyd = np.zeros(3, dtype=np.float64)
    v_cat = np.zeros(3, dtype=np.float64)
    n_h, n_c = 0, 0
    for i, ch in enumerate(seq):
        rad = sc[i] - ca[i]
        rad_perp = rad - np.dot(rad, axis) * axis
        if np.linalg.norm(rad_perp) < 1e-6:
            continue
        if ch in "FWYILVM":
            v_hyd += rad_perp
            n_h += 1
        elif ch in "KRH":
            v_cat += rad_perp
            n_c += 1
    if n_h == 0 or n_c == 0 or np.linalg.norm(v_hyd) < 1e-6 or np.linalg.norm(v_cat) < 1e-6:
        return float("nan")
    cos_ang = np.clip(np.dot(v_hyd, v_cat) / (np.linalg.norm(v_hyd) * np.linalg.norm(v_cat) + 1e-12), -1.0, 1.0)
    return float(math.degrees(math.acos(cos_ang)))


def _mutate_seq(seq: str, subs: List[Tuple[int, str]]) -> str:
    arr = list(seq)
    for pos, aa in subs:
        if 0 <= pos < len(arr):
            arr[pos] = aa
    return "".join(arr)


def _apply_named_mutations(seq: str, spec: str) -> str:
    arr = list(seq)
    for token in spec.split("+"):
        wt, mut, pos1 = token[0].upper(), token[-1].upper(), int(token[1:-1])
        if arr[pos1 - 1] != wt:
            raise ValueError(f"Mutation {token} mismatch on {seq}: pos {pos1} is {arr[pos1-1]}, expected {wt}")
        arr[pos1 - 1] = mut
    return "".join(arr)


@torch.no_grad()
def _infer_single_seq_details(
    model: torch.nn.Module,
    seq: str,
    esm_t: torch.Tensor,
    coords_t: torch.Tensor,
    aaindex_csv: Path,
    device: torch.device,
) -> Dict[str, Any]:
    L = len(seq)
    tensors = encode_sequence_tensors(
        sequences=[seq],
        labels=np.array([1], dtype=np.int64),
        group_ids=np.array([0], dtype=np.int64),
        aaindex_csv=aaindex_csv,
        max_len=L,
    )
    batch = {
        "esm_emb": esm_t.unsqueeze(0).to(device),
        "coords_5atom": coords_t.unsqueeze(0).to(device),
        "aa_ids": tensors["aa_ids"].to(device),
        "mask": tensors["mask"].to(device),
        "labels": tensors["labels"].float().to(device),
        "lengths": tensors["lengths"].to(device),
        "cysteines": tensors["cysteines"].to(device),
        "physico_6d": tensors["physico_6d"].to(device),
        "blosum62": tensors["blosum62"].to(device),
        "aaindex_summary": tensors["aaindex_summary"].to(device),
        "fegs_global": tensors["fegs_global"].to(device),
    }
    model.eval()
    logit = model(batch, record_diagnostics=True)
    prob = float(torch.sigmoid(logit).item())
    alpha = (
        model.last_residue_importance[0, :L].detach().cpu().numpy().tolist()
        if getattr(model, "last_residue_importance", None) is not None
        else [1.0 / L] * L
    )
    dip_opp_internal = (
        float(model.last_dipole_opp[0].mean().item())
        if getattr(model, "last_dipole_opp", None) is not None
        else float("nan")
    )
    dip_deg = _geometric_dipole_opposition_deg(seq, coords_t.cpu().numpy())
    return {
        "sequence": seq,
        "prob": round(prob, 6),
        "logit": round(float(logit.item()), 6),
        "alpha": [round(float(a), 6) for a in alpha],
        "internal_dipole_opp": round(dip_opp_internal, 5) if math.isfinite(dip_opp_internal) else None,
        "geo_dipole_angle_deg": round(dip_deg, 2) if math.isfinite(dip_deg) else None,
        "net_charge": int(seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")),
        "n_cys": int(seq.count("C")),
    }


def stage4_refolded_mutagenesis(
    mode: str,
    data_dir: Path,
    results_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"[STAGE 4] ESM2-650M + ESMFold Refolded Mutagenesis (mode={mode})")
    print("=" * 78, flush=True)

    out_path = results_dir / "mutagenesis_refold.json"
    if out_path.is_file():
        try:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if cached.get("mode") == mode and cached.get("completed"):
                print(f"[RESUME-SKIP] Mutagenesis results already complete at {out_path.name}", flush=True)
                return cached
        except Exception:
            pass

    cand_ckpts = [
        ckpt_dir / "best_peptitox_5fold.pth",
        ckpt_dir / "folds__peptitox_5fold__full_model__seed42.pth",
        ckpt_dir / "best.pth",
    ]
    ckpt_path = None
    ck = None
    for cand in cand_ckpts:
        if cand.is_file():
            loaded = torch.load(cand, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and loaded.get("fold_state_dicts"):
                ckpt_path = cand
                ck = loaded
                break
    if ck is None or ckpt_path is None:
        raise FileNotFoundError(f"No 5-fold TopoTox checkpoint with fold_state_dicts found in {cand_ckpts}")

    fold_sds = ck["fold_state_dicts"]
    fold_models: Dict[int, torch.nn.Module] = {}
    for f_i in sorted(fold_sds.keys()):
        m = build_model("TopoTox", "full_model").to(device)
        m.load_state_dict(fold_sds[f_i], strict=True)
        m.eval()
        fold_models[int(f_i)] = m

    bundle = load_benchmark_bundle(data_dir=data_dir)
    seqs_all = bundle["sequences"]
    labels_all = bundle["labels"].cpu().numpy().astype(np.int64)
    cys_all = bundle["cysteines"].cpu().numpy().astype(np.int64)
    folds_spec = bundle["splits"]["peptitox_5fold"]["folds"]

    row_to_fold: Dict[int, int] = {}
    for fd in folds_spec:
        for idx in fd["test"]:
            row_to_fold[int(idx)] = int(fd["fold"])
    seq_to_row = {s: i for i, s in enumerate(seqs_all)}
    aaindex_csv = RAW_DIR / "aaindex1.csv"

    cand_linear, cand_disulf = [], []
    for idx, seq in enumerate(seqs_all):
        if int(labels_all[idx]) != 1 or not (18 <= len(seq) <= 45):
            continue
        f_i = row_to_fold[idx]
        L = len(seq)
        det = _infer_single_seq_details(
            fold_models[f_i], seq, bundle["esm_emb"][idx, :L].float(), bundle["coords_5atom"][idx, :L].float(), aaindex_csv, device
        )
        if int(cys_all[idx]) == 0:
            cand_linear.append((det["prob"], idx, det))
        elif int(cys_all[idx]) >= 3:
            cand_disulf.append((det["prob"], idx, det))

    cand_linear.sort(key=lambda x: (-x[0], x[1]))
    cand_disulf.sort(key=lambda x: (-x[0], x[1]))
    n_per_group = 2 if mode == "dry-run" else 15
    selected_cohort = (
        [("linear_C0", idx, det) for _, idx, det in cand_linear[:n_per_group]]
        + [("disulfide_C3plus", idx, det) for _, idx, det in cand_disulf[:n_per_group]]
    )

    ks = [1, 2] if mode == "dry-run" else [1, 2, 3, 4]
    rng = np.random.RandomState(2026)
    cohort_plan: List[Dict[str, Any]] = []
    all_mut_seqs: List[str] = []
    pdb_target_seqs: List[str] = []

    for group_tag, idx, wt_det in selected_cohort:
        seq = wt_det["sequence"]
        alpha = np.asarray(wt_det["alpha"], dtype=np.float64)
        non_ala = [i for i, ch in enumerate(seq) if ch != "A"]
        non_ala_non_cys = [i for i, ch in enumerate(seq) if ch not in ("A", "C")]
        order_desc = sorted(non_ala, key=lambda i: (-alpha[i], i))
        order_asc = sorted(non_ala, key=lambda i: (alpha[i], i))
        order_rand = list(non_ala)
        rng.shuffle(order_rand)
        order_noncys_desc = sorted(non_ala_non_cys, key=lambda i: (-alpha[i], i))

        muts = {}
        for k in ks:
            if len(order_desc) >= k:
                for strat, ord_idx in [("top", order_desc[:k]), ("bottom", order_asc[:k]), ("random", order_rand[:k])]:
                    m_seq = _mutate_seq(seq, [(p, "A") for p in ord_idx])
                    muts[f"{strat}_k{k}"] = {
                        "sequence": m_seq,
                        "positions_1based": [int(p + 1) for p in ord_idx],
                        "n_cys_mutated": int(sum(1 for p in ord_idx if seq[p] == "C")),
                    }
                    all_mut_seqs.append(m_seq)
                if group_tag == "disulfide_C3plus" and len(order_noncys_desc) >= k:
                    nc_idx = order_noncys_desc[:k]
                    m_seq = _mutate_seq(seq, [(p, "A") for p in nc_idx])
                    muts[f"top_noncys_k{k}"] = {
                        "sequence": m_seq,
                        "positions_1based": [int(p + 1) for p in nc_idx],
                        "n_cys_mutated": 0,
                    }
                    all_mut_seqs.append(m_seq)

        cohort_plan.append({"group": group_tag, "row_id": int(idx), "fold": int(row_to_fold[idx]), "wt": wt_det, "mutants": muts})

    walkthrough_defs = [
        {
            "case_id": "Case_A_row1377_Linear_Helix",
            "sequence": CASE_A_SEQ,
            "mutations": [
                ("targeted_hydro_wedge", "I2S"),
                ("targeted_hydro_wedge", "W4S"),
                ("targeted_hydro_wedge", "F14S"),
                ("targeted_hydro_wedge", "I2S+F14S"),
                ("targeted_hydro_wedge", "W4S+F14S"),
                ("targeted_hydro_wedge", "I2S+W4S+F14S"),
                ("targeted_hydro_wedge", "I2S+W4S+M8S+F14S"),
                ("targeted_hydro_wedge", "I2A+W4A+F14A"),
                ("control_low_alpha", "H23S"),
                ("control_low_alpha", "Q19S"),
                ("control_low_alpha", "Q19S+H23S"),
                ("control_low_alpha", "Q19S+H23S+G25S"),
                ("control_low_alpha", "Q19A+H23A+G25A"),
            ],
        },
        {
            "case_id": "Case_1_row3380_Linear_Helix",
            "sequence": CASE_1_SEQ,
            "mutations": [
                ("targeted_hydro_wedge", "M4S"),
                ("targeted_hydro_wedge", "F8S"),
                ("targeted_hydro_wedge", "M4S+F8S"),
                ("targeted_hydro_wedge", "M4S+F8S+H20S"),
                ("targeted_hydro_wedge", "M4A+F8A+H20A"),
                ("control_low_alpha", "L26S"),
                ("control_low_alpha", "Q27S"),
                ("control_low_alpha", "L26S+Q27S"),
                ("control_low_alpha", "G3S+L26S+Q27S"),
                ("control_low_alpha", "G3A+L26A+Q27A"),
            ],
        },
        {
            "case_id": "Case_C_row3712_TwoDisulfide_Venom",
            "sequence": CASE_C_SEQ,
            "mutations": [
                ("disulfide_disruption", "C3A+C26A"),
                ("disulfide_disruption", "C7A+C30A"),
                ("disulfide_disruption", "C3A+C7A+C26A+C30A"),
                ("targeted_noncys_core", "I14S"),
                ("targeted_noncys_core", "L34S"),
                ("targeted_noncys_core", "I14S+L34S"),
                ("targeted_noncys_core", "L13S+I14S+L34S"),
                ("control_low_alpha", "K9A"),
                ("control_low_alpha", "K12A"),
                ("control_low_alpha", "K9A+K12A"),
                ("control_low_alpha", "K9A+K12A+K16A"),
            ],
        },
    ]

    walkthrough_plan: List[Dict[str, Any]] = []
    for wdef in walkthrough_defs:
        wt_seq = wdef["sequence"]
        pdb_target_seqs.append(wt_seq)
        all_mut_seqs.append(wt_seq)
        entries = []
        for cat, mspec in wdef["mutations"]:
            m_seq = _apply_named_mutations(wt_seq, mspec)
            entries.append({"category": cat, "mutation": mspec, "sequence": m_seq})
            all_mut_seqs.append(m_seq)
            pdb_target_seqs.append(m_seq)
        walkthrough_plan.append({**wdef, "entries": entries})

    unique_mut_seqs = list(dict.fromkeys(all_mut_seqs))
    unique_pdb_seqs = set(pdb_target_seqs)
    mut_cache_root = (data_dir / "mutagenesis_dry_cache") if mode == "dry-run" else (SCRIPT_DIR / "Data_mutagenesis")

    esm_map: Dict[str, torch.Tensor] = {}
    geo_map: Dict[str, torch.Tensor] = {}
    pdb_map: Dict[str, str] = {}

    if mode == "dry-run":
        for seq in unique_mut_seqs:
            e_t, c_t, pdb_s = _synthetic_esm_and_coords(seq, label_hint=1, seed=999)
            esm_map[seq] = e_t
            geo_map[seq] = c_t
            if seq in unique_pdb_seqs:
                pdb_map[seq] = pdb_s
    else:
        reuse_sibling_named_feature_cache("Data_mutagenesis", mut_cache_root, sequences=unique_mut_seqs, include_pdbs=True)
        dev_s = str(device)
        extract_esm2_and_esmfold_if_missing(list(unique_pdb_seqs), mut_cache_root, device=dev_s, save_pdbs=True)
        rem_seqs = [s for s in unique_mut_seqs if s not in unique_pdb_seqs]
        if rem_seqs:
            extract_esm2_and_esmfold_if_missing(rem_seqs, mut_cache_root, device=dev_s, save_pdbs=False)

        for seq in unique_mut_seqs:
            esm_map[seq] = load_raw_tensor_safe(mut_cache_root / "esm_embedding" / f"{seq}.pt")
            geo_map[seq] = load_raw_tensor_safe(mut_cache_root / "structure_local" / f"{seq}.tensor")
            if seq in unique_pdb_seqs:
                pdb_f = mut_cache_root / "pdbs" / f"{seq}.pdb"
                if pdb_f.is_file():
                    pdb_map[seq] = pdb_f.read_text(encoding="utf-8")

    cohort_records: List[Dict[str, Any]] = []
    agg_drops: Dict[str, Dict[str, List[float]]] = {}

    for item in cohort_plan:
        f_i = item["fold"]
        model = fold_models[f_i]
        wt_seq = item["wt"]["sequence"]
        wt_p = float(item["wt"]["prob"])
        wt_ca = bundle["coords_5atom"][item["row_id"], : len(wt_seq), 1, :].cpu().numpy()
        g_tag = item["group"]
        agg_drops.setdefault(g_tag, {})
        agg_drops.setdefault("all", {})

        eval_muts = {}
        for mkey, mobj in item["mutants"].items():
            m_seq = mobj["sequence"]
            det = _infer_single_seq_details(model, m_seq, esm_map[m_seq], geo_map[m_seq], aaindex_csv, device)
            dp = float(wt_p - det["prob"])
            rmsd = _kabsch_rmsd(wt_ca, geo_map[m_seq][:, 1, :].cpu().numpy())
            eval_muts[mkey] = {
                **mobj,
                "prob": det["prob"],
                "delta_prob": round(dp, 6),
                "ca_rmsd_A": round(rmsd, 3),
                "geo_dipole_angle_deg": det["geo_dipole_angle_deg"],
                "internal_dipole_opp": det["internal_dipole_opp"],
            }
            agg_drops[g_tag].setdefault(mkey, []).append(dp)
            agg_drops["all"].setdefault(mkey, []).append(dp)

        cohort_records.append(
            {
                "group": g_tag,
                "row_id": item["row_id"],
                "fold": f_i,
                "wt_sequence": wt_seq,
                "wt_prob": wt_p,
                "wt_geo_dipole_angle_deg": item["wt"]["geo_dipole_angle_deg"],
                "mutants": eval_muts,
            }
        )

    faithfulness_summary: Dict[str, Any] = {}
    for g_key, dmap in agg_drops.items():
        g_out: Dict[str, Any] = {}
        for k in ks:
            top_v = np.asarray(dmap.get(f"top_k{k}", []), dtype=np.float64)
            bot_v = np.asarray(dmap.get(f"bottom_k{k}", []), dtype=np.float64)
            rnd_v = np.asarray(dmap.get(f"random_k{k}", []), dtype=np.float64)
            nc_v = np.asarray(dmap.get(f"top_noncys_k{k}", []), dtype=np.float64)

            def _w_p(a: np.ndarray, b: np.ndarray) -> Optional[float]:
                if len(a) >= 2 and len(a) == len(b) and not np.allclose(a - b, 0.0):
                    try:
                        return round(float(stats.wilcoxon(a, b, alternative="greater").pvalue), 6)
                    except Exception:
                        return None
                return None

            entry = {
                "n": int(len(top_v)),
                "top_mean_drop": round(float(top_v.mean()), 5) if len(top_v) else None,
                "top_std_drop": round(float(top_v.std(ddof=1)), 5) if len(top_v) > 1 else 0.0,
                "bottom_mean_drop": round(float(bot_v.mean()), 5) if len(bot_v) else None,
                "bottom_std_drop": round(float(bot_v.std(ddof=1)), 5) if len(bot_v) > 1 else 0.0,
                "random_mean_drop": round(float(rnd_v.mean()), 5) if len(rnd_v) else None,
                "random_std_drop": round(float(rnd_v.std(ddof=1)), 5) if len(rnd_v) > 1 else 0.0,
                "wilcoxon_p_top_gt_bottom": _w_p(top_v, bot_v),
                "wilcoxon_p_top_gt_random": _w_p(top_v, rnd_v),
            }
            if len(nc_v):
                entry["top_noncys_mean_drop"] = round(float(nc_v.mean()), 5)
                entry["wilcoxon_p_top_noncys_gt_bottom"] = _w_p(nc_v, bot_v)
            g_out[f"k={k}"] = entry
        faithfulness_summary[g_key] = g_out

    walkthrough_results: List[Dict[str, Any]] = []
    for witem in walkthrough_plan:
        wt_seq = witem["sequence"]
        row_id = seq_to_row.get(wt_seq)
        use_folds = [row_to_fold[row_id]] if row_id is not None else sorted(fold_models.keys())

        def _eval_seq_avg(seq: str) -> Dict[str, Any]:
            dets = [
                _infer_single_seq_details(fold_models[f_i], seq, esm_map[seq], geo_map[seq], aaindex_csv, device)
                for f_i in use_folds
            ]
            avg = dict(dets[0])
            avg["prob"] = round(float(np.mean([d["prob"] for d in dets])), 6)
            avg["logit"] = round(float(np.mean([d["logit"] for d in dets])), 6)
            avg["alpha"] = [round(float(x), 6) for x in np.mean([d["alpha"] for d in dets], axis=0)]
            return avg

        wt_det = _eval_seq_avg(wt_seq)
        wt_ca = geo_map[wt_seq][:, 1, :].cpu().numpy()
        mut_rows = []
        for ent in witem["entries"]:
            m_seq = ent["sequence"]
            mdet = _eval_seq_avg(m_seq)
            rmsd = _kabsch_rmsd(wt_ca, geo_map[m_seq][:, 1, :].cpu().numpy())
            dp = float(wt_det["prob"] - mdet["prob"])
            mut_rows.append(
                {
                    "category": ent["category"],
                    "mutation": ent["mutation"],
                    "sequence": m_seq,
                    "prob": mdet["prob"],
                    "delta_prob": round(dp, 6),
                    "net_charge": mdet["net_charge"],
                    "ca_rmsd_A": round(rmsd, 3),
                    "geo_dipole_angle_deg": mdet["geo_dipole_angle_deg"],
                    "internal_dipole_opp": mdet["internal_dipole_opp"],
                    "alpha": mdet["alpha"],
                    "pdb": pdb_map.get(m_seq),
                }
            )
        walkthrough_results.append(
            {
                "case_id": witem["case_id"],
                "held_out_folds": use_folds,
                "wt": {**wt_det, "pdb": pdb_map.get(wt_seq)},
                "mutants": mut_rows,
            }
        )

    payload = {
        "mode": mode,
        "completed": True,
        "checkpoint_used": str(ckpt_path.name),
        "n_cohort_peptides": len(cohort_records),
        "ks": ks,
        "faithfulness_summary": faithfulness_summary,
        "cohort_records": cohort_records,
        "walkthroughs": walkthrough_results,
    }
    _atomic_json(out_path, payload)
    return payload


def _write_executive_report(results_dir: Path, master_summary: Dict[str, Any], ext_summary: Dict[str, Any]) -> None:
    lines = [
        f"# TopoTox Executive Report (`mode={master_summary.get('mode')}`)",
        "",
    ]
    for ds_name in ("peptitox_5fold", "peptitox_edit80", "peptitox_edit50"):
        ds = master_summary.get("datasets", {}).get(ds_name)
        if not ds:
            continue
        lines += [
            f"## Benchmark: `{ds_name}`",
            "",
            "| Method | MCC | AUROC | AUPRC | F1 | Accuracy | FDR | ECE |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for e in ds.get("main_comparison", []):
            m = e["metrics"]
            lines.append(
                f"| {e['display_name']} | {m['MCC']['mean']:.4f}±{m['MCC']['std']:.4f} | "
                f"{m['AUROC']['mean']:.4f} | {m['AUPRC']['mean']:.4f} | {m['F1']['mean']:.4f} | "
                f"{m['Accuracy']['mean']:.4f} | {m['FDR']['mean']:.4f} | {m['ECE']['mean']:.4f} |"
            )
        lines.append("")

    if ext_summary.get("cohorts"):
        lines += ["## Independent External Blind Cohorts", ""]
        for cname, cdata in ext_summary["cohorts"].items():
            lines += [
                f"### Cohort: `{cname}` (N={cdata['total_samples']})",
                "",
                "| Model | All MCC | All AUROC | All AUPRC | <80% MCC | <40% MCC | <40% AUROC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for vid, minfo in cdata["models"].items():
                st = minfo["strata"]
                m_all = st.get("All", {}).get("seed_mean", {})
                m_80 = st.get("lt80_ID", {}).get("seed_mean", {})
                m_40 = st.get("lt40_ID", {}).get("seed_mean", {})
                lines.append(
                    f"| {minfo['display_name']} | {m_all.get('MCC', 0):.4f} | {m_all.get('AUROC', 0):.4f} | "
                    f"{m_all.get('AUPRC', 0):.4f} | {m_80.get('MCC', 0):.4f} | "
                    f"{m_40.get('MCC', 0):.4f} | {m_40.get('AUROC', 0):.4f} |"
                )
            lines.append("")

    (results_dir / "TOPOTOX_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _package_only_tar(results_dir: Path, ckpt_dir: Path, bundle_out: Path) -> None:
    import tarfile

    best_ckpt_path = ckpt_dir / "best.pth"
    if not best_ckpt_path.is_file() or best_ckpt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing non-empty checkpoints/best.pth at {best_ckpt_path}")
    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_tar = bundle_out.resolve()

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run TopoTox training, evaluation, and mutagenesis experiments.")
    p.add_argument("--mode", choices=["full", "dry-run"], default="full")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--package-only", action="store_true")
    p.add_argument("--status", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mode = args.mode
    seeds = SEEDS_DRY if mode == "dry-run" else SEEDS_FULL

    data_dir = SCRIPT_DIR / ("data_dry_run" if mode == "dry-run" else "data")
    results_dir = SCRIPT_DIR / ("results_dry_run" if mode == "dry-run" else "results")
    ckpt_dir = SCRIPT_DIR / ("checkpoints_dry_run" if mode == "dry-run" else "checkpoints")
    bundle_out = (
        results_dir / "experiment_results_bundle.tar.gz"
        if mode == "dry-run"
        else SCRIPT_DIR / "experiment_results_bundle.tar.gz"
    )
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    if args.status:
        runs_dir = results_dir / "runs"
        n_runs = len(list(runs_dir.glob("*.json"))) if runs_dir.is_dir() else 0
        print(f"Completed CV Run JSONs : {n_runs}")
        print(f"External Eval Done     : {(results_dir / 'external_eval_summary.json').is_file()}")
        print(f"Mutagenesis Done       : {(results_dir / 'mutagenesis_refold.json').is_file()}")
        print(f"Master Summary Done    : {(results_dir / 'metrics_summary.json').is_file()}")
        if (results_dir / "logs" / "progress_status.json").is_file():
            print("Current Progress       :", (results_dir / "logs" / "progress_status.json").read_text(encoding="utf-8"))
        return

    if args.package_only:
        ext_sum = (
            json.loads((results_dir / "external_eval_summary.json").read_text(encoding="utf-8"))
            if (results_dir / "external_eval_summary.json").is_file()
            else {}
        )
        master_summary = run_evaluation_and_summary(
            results_dir=results_dir,
            data_dir=data_dir,
            ckpt_dir=ckpt_dir,
            device=device,
            verify=True,
            package=False,
        )
        _write_executive_report(results_dir, master_summary, ext_sum)
        _package_only_tar(results_dir, ckpt_dir, bundle_out)
        return

    t_global = time.perf_counter()
    ext_tp3, ext_up = stage0_prepare_all_data(mode=mode, data_dir=data_dir, device_str=device_str)
    stage1_main_benchmarks(
        mode=mode, seeds=seeds, data_dir=data_dir, results_dir=results_dir,
        ckpt_dir=ckpt_dir, device_str=device_str, use_amp=args.amp,
    )
    stage2_ablations_and_recipe_controls(
        mode=mode, seeds=seeds, data_dir=data_dir, results_dir=results_dir,
        ckpt_dir=ckpt_dir, device_str=device_str, use_amp=args.amp,
    )
    ext_sum = stage3_external_blind_evaluation(
        mode=mode,
        seeds=seeds,
        ext_bundles={"toxinpred3_external": ext_tp3, "uniprot_temporal": ext_up},
        results_dir=results_dir,
        ckpt_dir=ckpt_dir,
        device=device,
    )
    stage4_refolded_mutagenesis(
        mode=mode, data_dir=data_dir, results_dir=results_dir, ckpt_dir=ckpt_dir, device=device,
    )
    master_summary = run_evaluation_and_summary(
        results_dir=results_dir,
        data_dir=data_dir,
        ckpt_dir=ckpt_dir,
        device=device,
        verify=True,
        package=False,
    )
    _write_executive_report(results_dir, master_summary, ext_sum)
    _package_only_tar(results_dir, ckpt_dir, bundle_out)
    print(f"\n[ALL STAGES COMPLETE] mode={mode} | elapsed={time.perf_counter() - t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()

