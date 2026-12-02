#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Variable-length peptide dataset and mini-batch collation for TopoTox.

Loads pre-processed tensors from `{data_dir}/processed/peptitox_3864.pt`, merges
hydrated ESM-2 and 5-atom structure tensors when present, verifies split disjointness,
and trims each mini-batch to its maximum valid sequence length (<= 50).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from prepare_data import (
    CANONICAL_AA,
    AA_TO_ID,
    ESM2_DIM,
    MAX_PEPTIDE_LEN,
    load_raw_tensor_safe,
    resolve_server_feature_root,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"
AA_VOCAB = CANONICAL_AA

_BUNDLE_CACHE: Dict[str, Dict[str, Any]] = {}


def _resolve_feature_path(path_str: Optional[str], data_dir: Path) -> Optional[Path]:
    if not path_str:
        return None
    if path_str.startswith("~/"):
        cand = Path.home() / path_str[2:]
    else:
        cand = Path(path_str)
        if not cand.is_absolute():
            cand_rel_script = SCRIPT_DIR / cand
            cand_rel_data = data_dir / cand
            if cand_rel_script.is_dir():
                cand = cand_rel_script
            elif cand_rel_data.is_dir():
                cand = cand_rel_data
    return cand if cand.is_dir() else None


def _verify_splits_and_tensors(bundle: Dict[str, Any], pt_path: Path) -> None:
    sequences: List[str] = bundle["sequences"]
    n_total = len(sequences)
    if n_total == 0:
        raise ValueError(f"Empty dataset in {pt_path}")

    lengths = bundle["lengths"]
    mask = bundle["mask"]
    if lengths.shape != (n_total,):
        raise ValueError(f"Invalid lengths shape {tuple(lengths.shape)} in {pt_path}")
    if ((lengths < 1) | (lengths > MAX_PEPTIDE_LEN)).any():
        raise ValueError(f"Peptide lengths out of [1, {MAX_PEPTIDE_LEN}] bounds in {pt_path}")
    if not torch.equal(mask.long().sum(dim=1), lengths.long()):
        raise ValueError(f"Mask valid counts do not match sequence lengths in {pt_path}")

    tensor_keys = [
        "esm_emb",
        "coords_5atom",
        "physico_6d",
        "blosum62",
        "aaindex_summary",
        "fegs_global",
    ]
    for key in tensor_keys:
        if key not in bundle or not isinstance(bundle[key], torch.Tensor):
            raise KeyError(f"Missing required tensor '{key}' in loaded bundle from {pt_path}")
        if not torch.isfinite(bundle[key]).all():
            raise ValueError(f"Non-finite values (NaN/Inf) detected in tensor '{key}' from {pt_path}")

    if tuple(bundle["esm_emb"].shape) != (n_total, MAX_PEPTIDE_LEN, ESM2_DIM):
        raise ValueError(f"Unexpected esm_emb shape: {tuple(bundle['esm_emb'].shape)}")
    if tuple(bundle["coords_5atom"].shape) != (n_total, MAX_PEPTIDE_LEN, 5, 3):
        raise ValueError(f"Unexpected coords_5atom shape: {tuple(bundle['coords_5atom'].shape)}")

    splits = bundle.get("splits", {})
    group_ids = bundle["group_ids"].cpu().numpy()
    for split_name, split_info in splits.items():
        folds = split_info.get("folds", [])
        if len(folds) != 5:
            raise ValueError(f"Expected 5 folds for {split_name}, got {len(folds)}")
        outer_union: set[int] = set()
        for fd in folds:
            tr = set(int(i) for i in fd["train"])
            va = set(int(i) for i in fd.get("val", fd.get("validation", [])))
            te = set(int(i) for i in fd["test"])
            if (tr & va) or (tr & te) or (va & te):
                raise RuntimeError(f"Split leakage detected in {split_name} fold {fd.get('fold')}!")
            if len(tr) + len(va) + len(te) != n_total:
                raise RuntimeError(
                    f"Fold {fd.get('fold')} in {split_name} does not partition all {n_total} peptides!"
                )
            if split_name == "peptitox_edit80":
                g_tr = set(group_ids[list(tr)].tolist())
                g_va = set(group_ids[list(va)].tolist())
                g_te = set(group_ids[list(te)].tolist())
                if (g_tr & g_va) or (g_tr & g_te) or (g_va & g_te):
                    raise RuntimeError(
                        f"Homology cluster overlap detected in {split_name} fold {fd.get('fold')}!"
                    )
            if split_name == "peptitox_edit50" and "group_ids" in split_info:
                g50 = np.asarray(split_info["group_ids"], dtype=np.int64)
                g_tr = set(g50[list(tr)].tolist())
                g_va = set(g50[list(va)].tolist())
                g_te = set(g50[list(te)].tolist())
                if (g_tr & g_va) or (g_tr & g_te) or (g_va & g_te):
                    raise RuntimeError(
                        f"Remote-homology (<50%) cluster overlap detected in {split_name} fold {fd.get('fold')}!"
                    )
            outer_union |= te
        if len(outer_union) != n_total:
            raise RuntimeError(f"Outer test folds of {split_name} do not cover all {n_total} peptides!")


def load_benchmark_bundle(
    data_dir: Optional[Path | str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Loads and validates the complete benchmark tensor dictionary from `{data_dir}/processed/peptitox_3864.pt`,
    merging `{data_dir}/processed/peptitox_esm_3d_hydrated.pt` (or loading per-peptide `.pt`/`.tensor`
    files from `resolved_feature_root`) when `esm_emb`/`coords_5atom` are stored separately.
    """
    base_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    if not base_dir.is_absolute():
        base_dir = (Path.cwd() / base_dir).resolve()
    else:
        base_dir = base_dir.resolve()

    cache_key = str(base_dir)
    if use_cache and cache_key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[cache_key]

    proc_dir = base_dir / "processed"
    pt_path = proc_dir / "peptitox_3864.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset file not found at {pt_path}. Run `python3 prepare_data.py` first."
        )

    bundle: Dict[str, Any] = torch.load(pt_path, map_location="cpu", weights_only=False)
    sequences: List[str] = bundle["sequences"]
    n_total = len(sequences)

    if "esm_emb" not in bundle or "coords_5atom" not in bundle:
        hyd_name = bundle.get("hydrated_file") or "peptitox_esm_3d_hydrated.pt"
        hyd_path = proc_dir / hyd_name
        if hyd_path.is_file():
            hyd_obj = torch.load(hyd_path, map_location="cpu", weights_only=False)
            if hyd_obj.get("sequences") != sequences:
                raise ValueError(f"Sequence order mismatch between {pt_path} and {hyd_path}")
            bundle["esm_emb"] = hyd_obj["esm_emb"].float()
            bundle["coords_5atom"] = hyd_obj["coords_5atom"].float()
        else:
            is_dry = "dry_run" in str(base_dir).lower()
            feat_root = _resolve_feature_path(bundle.get("resolved_feature_root"), base_dir)
            if feat_root is None:
                feat_root, feat_stats = resolve_server_feature_root(
                    sequences,
                    allow_dry_run=is_dry,
                    dry_run_dir=base_dir if is_dry else None,
                )
            else:
                feat_stats = {"feature_root": str(feat_root)}
            if feat_root is None:
                raise FileNotFoundError(
                    f"Missing hydrated ESM2/ESMFold tensors ({hyd_path}) and no complete host feature directory found "
                    f"(stats={feat_stats}). Set PEPTI_DATA_ROOT=/path/to/Data or run `prepare_data.py --mode full --extract-if-missing`."
                )
            esm_padded = torch.zeros((n_total, MAX_PEPTIDE_LEN, ESM2_DIM), dtype=torch.float32)
            coords_padded = torch.zeros((n_total, MAX_PEPTIDE_LEN, 5, 3), dtype=torch.float32)
            esm_dir = feat_root / "esm_embedding"
            geo_dir = feat_root / "structure_local"
            for idx, seq in enumerate(sequences):
                L = len(seq)
                esm_t = load_raw_tensor_safe(esm_dir / f"{seq}.pt")
                geo_t = load_raw_tensor_safe(geo_dir / f"{seq}.tensor")
                if esm_t.shape != (L, ESM2_DIM):
                    raise ValueError(f"Invalid ESM2 shape {tuple(esm_t.shape)} for sequence length {L}")
                if geo_t.shape != (L, 5, 3):
                    raise ValueError(f"Invalid 3D structure shape {tuple(geo_t.shape)} for sequence length {L}")
                esm_padded[idx, :L] = esm_t
                coords_padded[idx, :L] = geo_t
            bundle["esm_emb"] = esm_padded
            bundle["coords_5atom"] = coords_padded

    _verify_splits_and_tensors(bundle, pt_path)
    if use_cache:
        _BUNDLE_CACHE[cache_key] = bundle
    return bundle


class PeptiToxDataset(Dataset):
    """Index-subset PyTorch Dataset backed by validated in-memory benchmark tensors."""

    def __init__(self, bundle: Dict[str, Any], indices: Sequence[int]):
        super().__init__()
        self.bundle = bundle
        self.indices = np.asarray(indices, dtype=np.int64)
        if self.indices.ndim != 1 or len(self.indices) == 0:
            raise ValueError("PeptiToxDataset requires a non-empty 1D index sequence")

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, pos: int) -> int:
        return int(self.indices[pos])


def make_collate_fn(bundle: Dict[str, Any]):
    """
    Creates a fast slice-based `collate_fn` that trims padded sequence axes dynamically
    to `L_batch = max(lengths_in_batch)` (`<= 50`).
    """
    esm_all = bundle["esm_emb"]
    coords_all = bundle["coords_5atom"]
    aa_ids_all = bundle["aa_ids"]
    mask_all = bundle["mask"]
    labels_all = bundle["labels"]
    lengths_all = bundle["lengths"]
    cysteines_all = bundle["cysteines"]
    physico_all = bundle["physico_6d"]
    blosum_all = bundle["blosum62"]
    aaindex_all = bundle["aaindex_summary"]
    fegs_all = bundle["fegs_global"]

    def collate_peptides(row_indices: List[int]) -> Dict[str, torch.Tensor]:
        idx = torch.as_tensor(row_indices, dtype=torch.long)
        lengths = lengths_all[idx]
        max_l = int(lengths.max().item())
        return {
            "esm_emb": esm_all[idx, :max_l].contiguous(),
            "coords_5atom": coords_all[idx, :max_l].contiguous(),
            "aa_ids": aa_ids_all[idx, :max_l].contiguous(),
            "mask": mask_all[idx, :max_l].contiguous(),
            "labels": labels_all[idx].float(),
            "lengths": lengths,
            "cysteines": cysteines_all[idx],
            "physico_6d": physico_all[idx, :max_l].contiguous(),
            "blosum62": blosum_all[idx, :max_l].contiguous(),
            "aaindex_summary": aaindex_all[idx, :max_l].contiguous(),
            "fegs_global": fegs_all[idx].contiguous(),
            "indices": idx,
        }

    return collate_peptides


def get_fold_dataloaders(
    data_dir: Optional[Path | str],
    dataset_name: str,
    fold_idx: int,
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Returns `(train_loader, val_loader, test_loader, fold_meta)` for `fold_idx` in `1..5`
    of `dataset_name` (`peptitox_5fold` or `peptitox_edit80`).
    """
    bundle = load_benchmark_bundle(data_dir=data_dir)
    splits = bundle["splits"]
    if dataset_name not in splits:
        raise KeyError(f"Unknown dataset_name '{dataset_name}'. Available: {list(splits.keys())}")

    folds = splits[dataset_name]["folds"]
    matched = [fd for fd in folds if int(fd["fold"]) == int(fold_idx)]
    if not matched:
        raise ValueError(f"Fold {fold_idx} not found in {dataset_name}")
    fd = matched[0]

    train_idx = fd["train"]
    val_idx = fd.get("val", fd.get("validation"))
    test_idx = fd["test"]

    train_ds = PeptiToxDataset(bundle, train_idx)
    val_ds = PeptiToxDataset(bundle, val_idx)
    test_ds = PeptiToxDataset(bundle, test_idx)
    collate_fn = make_collate_fn(bundle)

    gen = torch.Generator()
    gen.manual_seed(int(seed) * 100 + int(fold_idx))
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=gen,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin,
        drop_last=False,
    )

    fold_meta = {
        "fold": int(fold_idx),
        "train_indices": [int(i) for i in train_idx],
        "val_indices": [int(i) for i in val_idx],
        "test_indices": [int(i) for i in test_idx],
        "total_samples": int(len(bundle["sequences"])),
    }
    return train_loader, val_loader, test_loader, fold_meta

