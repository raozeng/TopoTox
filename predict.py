#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command-line inference and residue-level toxicophore attribution for TopoTox.

Loads a pretrained TopoTox checkpoint and predicts toxicity probabilities together
with per-residue attention weights (alpha_i).

Examples:
  # Live ESM2-650M + ESMFold inference on a peptide sequence (GPU recommended):
  python3 predict.py --sequence KIKWLKAMKSIAKFIAKKQMKKHLGGE \\
      --checkpoint checkpoints/best_peptitox_5fold.pth

  # Offline CPU/MPS test using synthetic L-peptide coordinates (no HF download):
  python3 predict.py --sequence KIKWLKAMKSIAKFIAKKQMKKHLGGE \\
      --checkpoint checkpoints/best_peptitox_5fold.pth --demo-synthetic

  # Batch inference on a pre-hydrated .pt bundle:
  python3 predict.py --input-pt data/processed/peptitox_esm_3d_hydrated.pt \\
      --checkpoint checkpoints/best_peptitox_edit80.pth --indices 1377,1815,3712
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from model import build_model
from prepare_data import (
    AA_TO_ID,
    CANONICAL_AA,
    ESM2_DIM,
    MAX_PEPTIDE_LEN,
    encode_sequence_tensors,
    generate_ideal_l_peptide_5atom_coords,
)

SCRIPT_DIR = Path(__file__).resolve().parent


def _load_checkpoint_models(
    ckpt_path: Path, device: torch.device
) -> Tuple[List[torch.nn.Module], Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    models: List[torch.nn.Module] = []
    if isinstance(ckpt, dict) and "fold_state_dicts" in ckpt and ckpt["fold_state_dicts"]:
        for fold_key in sorted(ckpt["fold_state_dicts"].keys()):
            m = build_model("TopoTox", "full_model").to(device)
            m.load_state_dict(ckpt["fold_state_dicts"][fold_key], strict=True)
            m.eval()
            models.append(m)
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        m = build_model("TopoTox", "full_model").to(device)
        m.load_state_dict(ckpt["state_dict"], strict=True)
        m.eval()
        models.append(m)
    else:
        raise ValueError(f"Unrecognized checkpoint format in {ckpt_path}")

    meta = {
        "checkpoint": str(ckpt_path),
        "dataset": ckpt.get("dataset", "unknown"),
        "seed": ckpt.get("seed", "unknown"),
        "cv_mean_mcc": ckpt.get("cv_mean_mcc", None),
        "num_ensemble_folds": len(models),
        "num_parameters": sum(p.numel() for p in models[0].parameters() if p.requires_grad),
    }
    return models, meta


def _extract_live_esm2_esmfold(
    sequences: List[str], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extracts frozen 33rd-layer ESM2-650M embeddings and 5-atom ESMFold coordinates."""
    from transformers import AutoTokenizer, EsmForProteinFolding, EsmModel

    esm_id = "facebook/esm2_t33_650M_UR50D"
    fold_id = "facebook/esmfold_v1"

    tok_esm = AutoTokenizer.from_pretrained(esm_id)
    mod_esm = EsmModel.from_pretrained(esm_id).to(device).eval()

    n = len(sequences)
    esm_out = torch.zeros((n, MAX_PEPTIDE_LEN, ESM2_DIM), dtype=torch.float32)
    with torch.no_grad():
        for i, seq in enumerate(sequences):
            enc = tok_esm(seq, return_tensors="pt", add_special_tokens=True).to(device)
            reps = mod_esm(**enc).last_hidden_state[0, 1 : 1 + len(seq)].float().cpu()
            esm_out[i, : len(seq)] = reps
    del mod_esm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tok_fold = AutoTokenizer.from_pretrained(fold_id)
    mod_fold = EsmForProteinFolding.from_pretrained(fold_id).to(device).eval()
    coords_out = torch.zeros((n, MAX_PEPTIDE_LEN, 5, 3), dtype=torch.float32)

    with torch.no_grad():
        for i, seq in enumerate(sequences):
            inp = tok_fold([seq], return_tensors="pt", add_special_tokens=False).to(device)
            out = mod_fold(**inp)
            pos14 = out.positions[-1, 0, : len(seq)].float().cpu().numpy()  # (L, 14, 3)
            atom14_mask = out.atom14_atom_exists[0, : len(seq)].float().cpu().numpy()  # (L, 14)
            c5 = np.zeros((len(seq), 5, 3), dtype=np.float32)
            # N=0, CA=1, C=2, O=3 in atom14 layout; R = heavy side-chain centroid (atoms 4..13)
            c5[:, :4, :] = pos14[:, :4, :]
            for r_i, ch in enumerate(seq):
                sc_mask = atom14_mask[r_i, 4:] > 0.5
                if ch == "G" or not sc_mask.any():
                    c5[r_i, 4, :] = pos14[r_i, 1, :]
                else:
                    c5[r_i, 4, :] = pos14[r_i, 4:][sc_mask].mean(axis=0)
            coords_out[i, : len(seq)] = torch.from_numpy(c5)
    del mod_fold
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return esm_out, coords_out


def _make_demo_synthetic_features(sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    n = len(sequences)
    esm_out = torch.zeros((n, MAX_PEPTIDE_LEN, ESM2_DIM), dtype=torch.float32)
    coords_out = torch.zeros((n, MAX_PEPTIDE_LEN, 5, 3), dtype=torch.float32)
    for i, seq in enumerate(sequences):
        h = int(hashlib.sha256(seq.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
        rng = np.random.RandomState(h)
        L = len(seq)
        esm_out[i, :L] = torch.from_numpy(rng.normal(0.0, 0.4, size=(L, ESM2_DIM)).astype(np.float32))
        coords_out[i, :L] = torch.from_numpy(generate_ideal_l_peptide_5atom_coords(seq, seed=h + 17))
    return esm_out, coords_out


@torch.no_grad()
def predict_batch(
    models: List[torch.nn.Module],
    batch: Dict[str, Any],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    b_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    probs_folds = []
    alphas_folds = []
    for m in models:
        logits = m(b_dev, record_diagnostics=True)
        probs_folds.append(torch.sigmoid(logits.float()).cpu().numpy())
        if getattr(m, "last_residue_importance", None) is not None:
            alphas_folds.append(m.last_residue_importance.float().cpu().numpy())
    probs = np.mean(np.stack(probs_folds, axis=0), axis=0)
    alphas = np.mean(np.stack(alphas_folds, axis=0), axis=0) if alphas_folds else np.zeros((len(probs), b_dev["mask"].shape[1]))
    return probs, alphas


def main() -> None:
    p = argparse.ArgumentParser(description="TopoTox pretrained inference & toxicophore attribution CLI.")
    p.add_argument("--checkpoint", type=Path, default=SCRIPT_DIR / "checkpoints" / "best_peptitox_5fold.pth")
    p.add_argument("--sequence", type=str, nargs="+", default=None, help="One or more peptide sequences (13-50 canonical AAs).")
    p.add_argument("--input-pt", type=Path, default=None, help="Optional pre-hydrated .pt bundle containing esm_emb & coords_5atom.")
    p.add_argument("--indices", type=str, default="0,1,2", help="Comma-separated row indices when using --input-pt.")
    p.add_argument("--demo-synthetic", action="store_true", help="Use synthetic L-peptide coordinates and embeddings for offline CPU testing.")
    p.add_argument("--top-k", type=int, default=5, help="Number of highest-attributed residues to report per peptide.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON output file.")
    args = p.parse_args()

    device = torch.device(args.device)
    models, meta = _load_checkpoint_models(args.checkpoint, device)

    if args.input_pt is not None:
        bundle = torch.load(args.input_pt, map_location="cpu", weights_only=False)
        idxs = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        seqs = [bundle["sequences"][i] for i in idxs]
        L_max = max(len(s) for s in seqs)
        batch = {
            "esm_emb": bundle["esm_emb"][idxs, :L_max],
            "coords_5atom": bundle["coords_5atom"][idxs, :L_max],
            "physico_6d": bundle["physico_6d"][idxs, :L_max],
            "mask": bundle["mask"][idxs, :L_max],
            "cys_mask": bundle["cys_mask"][idxs, :L_max],
            "lengths": bundle["lengths"][idxs],
            "aa_ids": bundle["aa_ids"][idxs, :L_max],
        }
    else:
        if not args.sequence:
            raise ValueError("Provide --sequence <SEQ> [...] or --input-pt <PATH>.")
        seqs = [s.strip().upper() for s in args.sequence]
        for s in seqs:
            if not (1 <= len(s) <= MAX_PEPTIDE_LEN) or any(ch not in CANONICAL_AA for ch in s):
                raise ValueError(f"Invalid peptide sequence '{s}' (must be 1-{MAX_PEPTIDE_LEN} canonical AAs).")
        enc = encode_sequence_tensors(
            sequences=seqs,
            labels=np.zeros(len(seqs), dtype=np.int64),
            group_ids=np.arange(len(seqs), dtype=np.int64),
            aaindex_csv=SCRIPT_DIR / "data" / "raw" / "aaindex1.csv",
            max_len=MAX_PEPTIDE_LEN,
        )
        if args.demo_synthetic:
            esm_t, coords_t = _make_demo_synthetic_features(seqs)
        else:
            esm_t, coords_t = _extract_live_esm2_esmfold(seqs, device)
        L_max = max(len(s) for s in seqs)
        batch = {
            "esm_emb": esm_t[:, :L_max],
            "coords_5atom": coords_t[:, :L_max],
            "physico_6d": enc["physico_6d"][:, :L_max],
            "mask": enc["mask"][:, :L_max],
            "cys_mask": enc["cys_mask"][:, :L_max],
            "lengths": enc["lengths"],
            "aa_ids": enc["aa_ids"][:, :L_max],
        }

    probs, alphas = predict_batch(models, batch, device)
    records = []
    for i, seq in enumerate(seqs):
        L = len(seq)
        p_val = float(probs[i])
        a_vec = alphas[i, :L]
        norm_a = a_vec * float(L)
        order = np.argsort(-a_vec)[: min(args.top_k, L)]
        top_res = [
            {"position": int(pos + 1), "residue": seq[pos], "alpha": round(float(a_vec[pos]), 5), "enrichment_alpha_x_L": round(float(norm_a[pos]), 3)}
            for pos in order
        ]
        records.append({
            "sequence": seq,
            "length": L,
            "num_cysteines": seq.count("C"),
            "toxicity_probability": round(p_val, 5),
            "prediction": "Toxic" if p_val > 0.5 else "Non-Toxic",
            "top_attributed_residues": top_res,
        })

    output = {"metadata": meta, "synthetic_demo_mode": bool(args.demo_synthetic), "predictions": records}
    print(json.dumps(output, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
