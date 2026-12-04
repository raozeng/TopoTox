#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Five-fold cross-validation training engine for TopoTox and competing baselines.

Supports standard BCE loss, optional cysteine/length-matched margin ranking,
inner-validation Platt scaling, and the ToxinPred 3.0 ExtraTrees baseline.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.nn.utils import clip_grad_norm_

from dataset import get_fold_dataloaders, load_benchmark_bundle
from model import (
    ABLATION_ALIASES,
    ABLATION_CONFIGS,
    BASELINE_REGISTRY,
    build_model,
    is_proposed_family,
    resolve_ablation_name,
)

SCRIPT_DIR = Path(__file__).resolve().parent

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def get_default_train_config(mode: str = "full") -> Dict[str, Any]:
    """Return default training hyperparameters (`epochs = 100` in full mode, `2` in dry-run)."""
    return {
        "epochs": 2 if mode == "dry-run" else 100,
        "batch_size": 16 if mode == "dry-run" else 64,
        "lr": 3e-4,
        "weight_decay": 1e-2,
        "warmup_epochs": 1 if mode == "dry-run" else 4,
        "grad_clip": 1.0,
        "rank_weight": 0.15,
        "rank_length_window": 5,
        "rank_margin": 1.0,
        "min_epochs": 1 if mode == "dry-run" else 20,
        "patience": 2 if mode == "dry-run" else 30,
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if len(y_t) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_t))
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        in_bin = (y_p >= lo) & (y_p <= hi) if b == 0 else (y_p > lo) & (y_p <= hi)
        if np.any(in_bin):
            ece += (float(np.sum(in_bin)) / n) * abs(float(np.mean(y_t[in_bin])) - float(np.mean(y_p[in_bin])))
    return float(ece)


def calculate_metrics(y_true: Any, y_prob: Any, threshold: float = 0.5) -> Dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.int64)
    prob = np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    prob = np.clip(prob, 0.0, 1.0)
    y_p = (prob > threshold).astype(np.int64)
    clipped = np.clip(prob, 1e-7, 1.0 - 1e-7)

    has_both = len(np.unique(y_t)) == 2
    auroc = float(roc_auc_score(y_t, prob)) if has_both else 0.5
    auprc = float(average_precision_score(y_t, prob)) if has_both else float(np.mean(y_t))
    mcc = float(matthews_corrcoef(y_t, y_p)) if (has_both and len(np.unique(y_p)) == 2) else 0.0
    acc = float(accuracy_score(y_t, y_p)) if len(y_t) > 0 else 0.0
    f1 = float(f1_score(y_t, y_p, zero_division=0)) if len(y_t) > 0 else 0.0

    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fdr = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    nll = float(-(y_t * np.log(clipped) + (1 - y_t) * np.log(1.0 - clipped)).mean()) if len(y_t) > 0 else 0.0
    brier = float(brier_score_loss(y_t, prob)) if len(y_t) > 0 else 0.0
    ece = expected_calibration_error(y_t, prob, n_bins=10)

    out = {
        "Sensitivity": sens,
        "Specificity": spec,
        "FDR": fdr,
        "Accuracy": acc,
        "F1": f1,
        "MCC": mcc,
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "ECE": ece,
        "FPR": fpr,
        "NLL": nll,
    }
    return {k: (0.0 if not math.isfinite(v) else float(v)) for k, v in out.items()}


def matched_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    cysteines: torch.Tensor,
    lengths: torch.Tensor,
    length_window: int = 5,
    margin: float = 1.0,
) -> torch.Tensor:
    c = cysteines.to(logits.device)
    l = lengths.to(logits.device)
    y = labels.to(logits.device)
    band_id = torch.where(c == 0, 0, torch.where(c <= 2, 1, 2))
    eligible = (
        (y[:, None] > 0.5)
        & (y[None, :] < 0.5)
        & (band_id[:, None] == band_id[None, :])
        & ((l[:, None] - l[None, :]).abs() <= length_window)
    )
    pair_loss = F.softplus(margin - (logits[:, None] - logits[None, :]))
    losses = []
    for b_idx in (0, 1, 2):
        m = eligible & (band_id[:, None] == b_idx)
        if bool(m.any().item()):
            losses.append(pair_loss[m].mean())
    return torch.stack(losses).mean() if losses else (logits.sum() * 0.0)


def make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> Tuple[torch.optim.Optimizer, Dict[str, int]]:
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if (
            getattr(param, "_no_weight_decay", False)
            or param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in lname
            or "bn" in lname
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.98), eps=1e-8)
    audit = {
        "decay_tensors": len(decay_params),
        "decay_numel": int(sum(p.numel() for p in decay_params)),
        "no_decay_tensors": len(no_decay_params),
        "no_decay_numel": int(sum(p.numel() for p in no_decay_params)),
    }
    return opt, audit


def make_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(int(warmup_epochs), 1)
    total = max(int(epochs), warmup + 1)

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        progress = min(float(epoch_idx - warmup) / float(max(total - warmup, 1)), 1.0)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_ranking: bool = False,
    rank_weight: float = 0.15,
    rank_length_window: int = 5,
    rank_margin: float = 1.0,
    grad_clip: float = 1.0,
    use_amp: bool = False,
) -> float:
    """Run one training epoch over the dataloader and return mean loss."""
    model.train()
    total_loss = 0.0
    total_items = 0
    amp_enabled = bool(use_amp and device.type == "cuda")

    for raw_batch in loader:
        batch = _move_batch_to_device(raw_batch, device)
        labels = batch["labels"]
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(batch)
            loss = criterion(logits.float(), labels.float())
            if use_ranking and rank_weight > 0.0:
                r_loss = matched_margin_loss(
                    logits.float(),
                    labels.float(),
                    batch["cysteines"],
                    batch["lengths"],
                    length_window=rank_length_window,
                    margin=rank_margin,
                )
                loss = loss + float(rank_weight) * r_loss
            aux = getattr(model, "last_aux_loss", 0.0)
            if isinstance(aux, torch.Tensor):
                loss = loss + aux.float()

        loss.backward()
        if grad_clip > 0.0:
            clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        bs = int(labels.size(0))
        total_loss += float(loss.detach().item()) * bs
        total_items += bs

    return total_loss / max(total_items, 1)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate a dataloader split and return (mean_bce, metrics, probs, labels)."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    probs_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    for raw_batch in loader:
        batch = _move_batch_to_device(raw_batch, device)
        labels = batch["labels"]
        logits = model(batch).float()
        loss = criterion(logits, labels.float())
        bs = int(labels.size(0))
        total_loss += float(loss.item()) * bs
        total_items += bs

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        probs_list.append(probs)
        labels_list.append(labels.detach().cpu().numpy().astype(np.int64))

    all_probs = np.concatenate(probs_list, axis=0)
    all_labels = np.concatenate(labels_list, axis=0)
    metrics = calculate_metrics(all_labels, all_probs, threshold=0.5)
    return total_loss / max(total_items, 1), metrics, all_probs, all_labels


def calibrate_head_on_inner_val(model: nn.Module, val_loader: Any, device: torch.device) -> Tuple[float, float]:
    """Fit L2-regularized two-parameter Platt scaling on the inner validation split."""
    model.eval()
    zs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    with torch.no_grad():
        for raw_batch in val_loader:
            batch = _move_batch_to_device(raw_batch, device)
            zs.append(model(batch).detach().cpu().float())
            ys.append(batch["labels"].detach().cpu().float())
    z_val = torch.cat(zs, dim=0)
    y_val = torch.cat(ys, dim=0)

    log_a = torch.zeros(1, requires_grad=True)
    bias_b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_a, bias_b], lr=0.25, max_iter=60, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        a = torch.exp(log_a).clamp(0.4, 2.5)
        reg = 0.01 * ((a - 1.0).square() + bias_b.square())
        loss = F.binary_cross_entropy_with_logits(a * z_val + bias_b, y_val) + reg.squeeze()
        loss.backward()
        return loss

    opt.step(closure)
    a_val = float(torch.exp(log_a.detach()).clamp(0.4, 2.5).item())
    b_val = float(bias_b.detach().clamp(-0.8, 0.8).item())

    last_linear = model.get_last_linear() if hasattr(model, "get_last_linear") else model.classifier[-1]  # type: ignore[index]
    with torch.no_grad():
        last_linear.weight.mul_(a_val)
        if last_linear.bias is not None:
            last_linear.bias.mul_(a_val).add_(b_val)
    return a_val, b_val


def resolve_variant_identity(model_name: str, ablation_name: Optional[str]) -> Tuple[str, str, Optional[str], str, str]:
    if model_name in BASELINE_REGISTRY and not ablation_name:
        return model_name, model_name, None, model_name, "baseline"

    if model_name in ABLATION_CONFIGS or model_name in ABLATION_ALIASES:
        eff_abl = resolve_ablation_name(model_name)
    else:
        eff_abl = resolve_ablation_name(ablation_name)

    if eff_abl == "full_model":
        return "full_model", "TopoTox", "full_model", "TopoTox (Ours)", "proposed"
    return eff_abl, "TopoMamba", eff_abl, eff_abl, "ablation"


def _update_progress_status(results_dir: Path, payload: Dict[str, Any]) -> None:
    log_dir = results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = log_dir / "progress_status.json"
    tmp_path = log_dir / "progress_status.json.tmp"
    payload["updated_at_epoch_sec"] = round(time.time(), 2)
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, status_path)


def _maybe_save_best_checkpoints(
    ckpt_dir: Path,
    exp_id: str,
    dataset_name: str,
    variant_id: str,
    seed: int,
    mode: str,
    n_params: int,
    fold_mean_mcc: float,
    best_fold_idx: int,
    best_fold_mcc: float,
    best_fold_state_dict: Dict[str, torch.Tensor],
    fold_state_dicts: Dict[int, Dict[str, torch.Tensor]],
) -> None:
    if variant_id != "full_model":
        return

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_meta = {
        "mode": mode,
        "exp_id": exp_id,
        "variant": variant_id,
        "model_name": "TopoMamba",
        "ablation_name": "full_model",
        "dataset": dataset_name,
        "seed": int(seed),
        "num_parameters": int(n_params),
        "cv_mean_mcc": float(fold_mean_mcc),
        "best_fold": int(best_fold_idx),
        "best_fold_mcc": float(best_fold_mcc),
        "state_dict": best_fold_state_dict,
    }
    ckpt_payload = {
        **base_meta,
        **({"fold_state_dicts": fold_state_dicts} if dataset_name == "peptitox_5fold" else {}),
    }

    exp_ckpt = ckpt_dir / f"best_{exp_id}.pth"
    if mode == "full" or not exp_ckpt.exists():
        torch.save(base_meta, exp_ckpt)

    ds_ckpt = ckpt_dir / f"best_{dataset_name}.pth"
    update_ds = True
    if ds_ckpt.is_file():
        try:
            prev = torch.load(ds_ckpt, map_location="cpu", weights_only=False)
            prev_mode = prev.get("mode", "dry-run")
            prev_mcc = float(prev.get("cv_mean_mcc", -2.0))
            if prev_mode == "full" and mode == "dry-run":
                update_ds = False
            elif prev_mode == mode and fold_mean_mcc < prev_mcc:
                update_ds = False
        except Exception:
            update_ds = True
    if update_ds:
        torch.save(ckpt_payload, ds_ckpt)

    master_ckpt = ckpt_dir / "best.pth"
    update_master = True
    if master_ckpt.is_file():
        try:
            prev = torch.load(master_ckpt, map_location="cpu", weights_only=False)
            prev_mode = prev.get("mode", "dry-run")
            prev_ds = prev.get("dataset", "")
            prev_mcc = float(prev.get("cv_mean_mcc", -2.0))
            if prev_mode == "full" and mode == "dry-run":
                update_master = False
            elif prev_mode == mode:
                if prev_ds == "peptitox_5fold" and dataset_name != "peptitox_5fold":
                    update_master = False
                elif prev_ds == dataset_name and fold_mean_mcc < prev_mcc:
                    update_master = False
        except Exception:
            update_master = True
    if update_master:
        torch.save(ckpt_payload, master_ckpt)
        print(
            f"[checkpoint] Saved master checkpoints/best.pth "
            f"(mode={mode}, dataset={dataset_name}, seed={seed}, cv_MCC={fold_mean_mcc:.4f})",
            flush=True,
        )


def run_cv_experiment(
    dataset_name: str,
    model_name: str = "TopoTox",
    ablation_name: Optional[str] = None,
    seed: int = 42,
    mode: str = "full",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    data_dir: Optional[Path | str] = None,
    results_dir: Optional[Path | str] = None,
    ckpt_dir: Optional[Path | str] = None,
    device_str: Optional[str] = None,
    num_workers: int = 0,
    use_amp: bool = False,
    skip_existing: bool = True,
    force_rerun: bool = False,
    use_ranking_override: Optional[bool] = None,
    use_platt_override: Optional[bool] = None,
    variant_id_override: Optional[str] = None,
    display_name_override: Optional[str] = None,
    save_fold_checkpoints: bool = False,
) -> Dict[str, Any]:
    """Run 5-fold cross-validation for a single `(dataset_name, variant, seed)` configuration."""
    defaults = get_default_train_config(mode=mode)
    eff_epochs = int(epochs if epochs is not None else defaults["epochs"])
    eff_bs = int(batch_size if batch_size is not None else defaults["batch_size"])
    eff_lr = float(lr if lr is not None else defaults["lr"])
    eff_wd = float(weight_decay if weight_decay is not None else defaults["weight_decay"])

    base_data_dir = Path(data_dir) if data_dir is not None else (
        SCRIPT_DIR / ("data_dry_run" if mode == "dry-run" else "data")
    )
    base_res_dir = Path(results_dir) if results_dir is not None else (
        SCRIPT_DIR / ("results_dry_run" if mode == "dry-run" else "results")
    )
    base_ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else (SCRIPT_DIR / "checkpoints")

    variant_id, canon_model, canon_abl, display_name, category = resolve_variant_identity(
        model_name, ablation_name
    )
    if variant_id_override:
        variant_id = str(variant_id_override)
    if display_name_override:
        display_name = str(display_name_override)
    exp_id = f"{dataset_name}__{variant_id}__seed{seed}"
    runs_dir = base_res_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_json = runs_dir / f"{exp_id}.json"
    partial_pt = runs_dir / f".partial__{exp_id}.pt"
    folds_ckpt_path = base_ckpt_dir / f"folds__{exp_id}.pth"

    spec_version = "topotox_v1"

    if skip_existing and not force_rerun and out_json.is_file():
        try:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            ckpt_ok = (not save_fold_checkpoints) or folds_ckpt_path.is_file()
            if (
                cached.get("mode") == mode
                and cached.get("ablation_spec_version") == spec_version
                and len(cached.get("fold_metrics", [])) == 5
                and ckpt_ok
            ):
                print(
                    f"[RESUME-SKIP] {exp_id} already completed | "
                    f"MCC={cached['fold_mean']['MCC']:.4f} | AUROC={cached['fold_mean']['AUROC']:.4f}",
                    flush=True,
                )
                return cached
        except Exception:
            pass

    device = torch.device(device_str) if device_str else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = load_benchmark_bundle(data_dir=base_data_dir)
    n_total = len(bundle["sequences"])
    proposed_flag = is_proposed_family(canon_model, canon_abl)

    # Plain BCE-Only is the default general-purpose deployment recipe (manuscript Section 2.5);
    # pass --use-ranking and/or --use-platt (or recipe overrides) for +Rank+Platt calibration.
    use_ranking = bool(use_ranking_override) if use_ranking_override is not None else False
    use_platt = bool(use_platt_override) if use_platt_override is not None else False

    completed_folds: Dict[int, Dict[str, Any]] = {}
    fold_state_dicts: Dict[int, Dict[str, torch.Tensor]] = {}
    oof_probs = np.full(n_total, np.nan, dtype=np.float64)
    oof_folds = np.zeros(n_total, dtype=np.int64)
    elapsed_prior = 0.0

    if not force_rerun and partial_pt.is_file():
        try:
            part = torch.load(partial_pt, map_location="cpu", weights_only=False)
            if part.get("mode") == mode and part.get("epochs") == eff_epochs and part.get("spec_version") == spec_version:
                completed_folds = part.get("completed_folds", {})
                fold_state_dicts = part.get("fold_state_dicts", {})
                oof_probs = part.get("oof_probs", oof_probs)
                oof_folds = part.get("oof_folds", oof_folds)
                elapsed_prior = float(part.get("elapsed_sec", 0.0))
                if completed_folds:
                    print(f"[FOLD-RESUME] Resuming {exp_id} from fold {len(completed_folds) + 1}/5", flush=True)
        except Exception:
            completed_folds = {}

    run_t0 = time.perf_counter()
    n_params = 0
    trainable_params = 0
    opt_audit: Dict[str, int] = {}
    curve_by_fold: Dict[int, List[Dict[str, float]]] = {}

    print(
        f"\n[TRAIN] {exp_id} ({display_name}) | mode={mode} | device={device} | "
        f"epochs={eff_epochs} | bs={eff_bs} | lr={eff_lr:g} | rank={use_ranking} | platt={use_platt}",
        flush=True,
    )

    for fold_idx in range(1, 6):
        train_loader, val_loader, test_loader, fold_meta = get_fold_dataloaders(
            data_dir=base_data_dir,
            dataset_name=dataset_name,
            fold_idx=fold_idx,
            batch_size=eff_bs,
            seed=seed,
            num_workers=num_workers,
        )

        seed_everything(int(seed) * 10 + fold_idx)
        model = build_model(canon_model, canon_abl).to(device)
        optimizer, opt_audit = make_optimizer(model, lr=eff_lr, weight_decay=eff_wd)
        n_params = int(sum(p.numel() for p in model.parameters()))
        trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        if fold_idx in completed_folds:
            curve_by_fold[fold_idx] = completed_folds[fold_idx].get("history", [])
            continue

        scheduler = make_cosine_warmup_scheduler(
            optimizer, epochs=eff_epochs, warmup_epochs=int(defaults["warmup_epochs"])
        )
        criterion = nn.BCEWithLogitsLoss()

        best_val_obj = float("inf")
        best_val_bce = float("inf")
        best_epoch = 1
        stale_epochs = 0
        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        fold_history: List[Dict[str, float]] = []
        fold_t0 = time.perf_counter()

        for epoch in range(1, eff_epochs + 1):
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                use_ranking=use_ranking,
                rank_weight=float(defaults["rank_weight"]),
                rank_length_window=int(defaults["rank_length_window"]),
                rank_margin=float(defaults["rank_margin"]),
                grad_clip=float(defaults["grad_clip"]),
                use_amp=use_amp,
            )
            val_bce, val_metrics, _, _ = evaluate_split(model, val_loader, criterion, device)
            scheduler.step()

            if not (math.isfinite(train_loss) and math.isfinite(val_bce)):
                raise RuntimeError(f"Non-finite loss in {exp_id} fold {fold_idx} epoch {epoch}")

            val_obj = val_bce - 0.05 * val_metrics["MCC"]
            if val_obj < best_val_obj:
                best_val_obj = val_obj
                best_val_bce = val_bce
                best_epoch = epoch
                stale_epochs = 0
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale_epochs += 1

            fold_history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": round(float(train_loss), 5),
                    "val_loss": round(float(val_bce), 5),
                    "val_mcc": round(float(val_metrics["MCC"]), 5),
                    "val_auroc": round(float(val_metrics["AUROC"]), 5),
                }
            )

            if epoch == 1 or epoch % 20 == 0 or epoch == eff_epochs:
                _update_progress_status(
                    base_res_dir,
                    {
                        "current_exp_id": exp_id,
                        "dataset": dataset_name,
                        "variant": variant_id,
                        "seed": seed,
                        "fold": fold_idx,
                        "epoch": epoch,
                        "epochs_total": eff_epochs,
                        "train_loss": round(float(train_loss), 4),
                        "val_bce": round(float(val_bce), 4),
                        "val_mcc": round(float(val_metrics["MCC"]), 4),
                        "best_epoch": best_epoch,
                    },
                )

            if mode == "full" and epoch >= int(defaults["min_epochs"]) and stale_epochs >= int(defaults["patience"]):
                break

        model.load_state_dict(best_weights, strict=True)
        platt_a, platt_b = 1.0, 0.0
        if use_platt:
            platt_a, platt_b = calibrate_head_on_inner_val(model, val_loader, device)

        calibrated_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if variant_id == "full_model" or save_fold_checkpoints:
            fold_state_dicts[fold_idx] = calibrated_cpu_state

        test_bce, test_metrics, test_probs, _ = evaluate_split(model, test_loader, criterion, device)
        test_indices = np.asarray(fold_meta["test_indices"], dtype=np.int64)
        oof_probs[test_indices] = test_probs
        oof_folds[test_indices] = fold_idx
        fold_sec = time.perf_counter() - fold_t0

        fold_entry = {
            "fold": int(fold_idx),
            "best_epoch": int(best_epoch),
            "epochs_ran": int(len(fold_history)),
            "fold_seconds": round(float(fold_sec), 2),
            "best_inner_val_bce": round(float(best_val_bce), 6),
            "outer_test_bce": round(float(test_bce), 6),
            "platt_scale": round(float(platt_a), 5),
            "platt_bias": round(float(platt_b), 5),
            **test_metrics,
        }
        completed_folds[fold_idx] = {**fold_entry, "history": fold_history}
        curve_by_fold[fold_idx] = fold_history

        print(
            f"  Fold {fold_idx}/5 | best_ep={best_epoch:03d}/{len(fold_history):03d} ({fold_sec:.1f}s) | "
            f"MCC={test_metrics['MCC']:.4f} | Acc={test_metrics['Accuracy']:.4f} | "
            f"Sens={test_metrics['Sensitivity']:.4f} | Spec={test_metrics['Specificity']:.4f} | "
            f"FDR={test_metrics['FDR']:.4f} | AUROC={test_metrics['AUROC']:.4f}",
            flush=True,
        )

        torch.save(
            {
                "mode": mode,
                "epochs": eff_epochs,
                "spec_version": spec_version,
                "completed_folds": completed_folds,
                "fold_state_dicts": fold_state_dicts,
                "oof_probs": oof_probs,
                "oof_folds": oof_folds,
                "elapsed_sec": elapsed_prior + (time.perf_counter() - run_t0),
            },
            partial_pt,
        )

    total_runtime = elapsed_prior + (time.perf_counter() - run_t0)
    ordered_fold_metrics: List[Dict[str, Any]] = []
    for f_i in range(1, 6):
        fm = copy.deepcopy(completed_folds[f_i])
        fm.pop("history", None)
        ordered_fold_metrics.append(fm)

    metric_keys = [
        "Sensitivity", "Specificity", "FDR", "Accuracy", "F1", "MCC",
        "AUROC", "AUPRC", "Brier", "ECE", "FPR", "NLL",
    ]
    fold_mean = {k: float(np.mean([fm[k] for fm in ordered_fold_metrics])) for k in metric_keys}
    fold_std = {k: float(np.std([fm[k] for fm in ordered_fold_metrics], ddof=1)) for k in metric_keys}

    all_labels_np = bundle["labels"].cpu().numpy().astype(np.int64)
    all_cys_np = bundle["cysteines"].cpu().numpy().astype(np.int64)
    all_len_np = bundle["lengths"].cpu().numpy().astype(np.int64)
    oof_metrics = calculate_metrics(all_labels_np, oof_probs, threshold=0.5)

    strata_masks = {
        "C0": all_cys_np == 0,
        "C1_2": (all_cys_np >= 1) & (all_cys_np <= 2),
        "C3plus": all_cys_np >= 3,
        "len_13_20": all_len_np <= 20,
        "len_21_35": (all_len_np >= 21) & (all_len_np <= 35),
        "len_36_50": all_len_np >= 36,
    }
    oof_strata_metrics: Dict[str, Dict[str, float]] = {}
    for s_name, s_mask in strata_masks.items():
        if int(np.sum(s_mask)) >= 2:
            oof_strata_metrics[s_name] = {
                "count": int(np.sum(s_mask)),
                **calculate_metrics(all_labels_np[s_mask], oof_probs[s_mask], threshold=0.5),
            }

    oof_dir = base_res_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    oof_npz_path = oof_dir / f"{exp_id}.npz"
    np.savez_compressed(
        oof_npz_path,
        oof_probs=oof_probs.astype(np.float64),
        oof_labels=all_labels_np,
        oof_folds=oof_folds,
        oof_cysteines=all_cys_np,
        oof_lengths=all_len_np,
    )

    max_ep_ran = max((len(curve_by_fold.get(f_i, [])) for f_i in range(1, 6)), default=0)
    agg_curve: List[Dict[str, float]] = []
    for ep_i in range(max_ep_ran):
        rows_ep = [curve_by_fold[f_i][ep_i] for f_i in range(1, 6) if ep_i < len(curve_by_fold.get(f_i, []))]
        if rows_ep:
            agg_curve.append(
                {
                    "epoch": int(ep_i + 1),
                    "train_loss": round(float(np.mean([r["train_loss"] for r in rows_ep])), 5),
                    "val_loss": round(float(np.mean([r["val_loss"] for r in rows_ep])), 5),
                    "val_mcc": round(float(np.mean([r["val_mcc"] for r in rows_ep])), 5),
                    "val_auroc": round(float(np.mean([r["val_auroc"] for r in rows_ep])), 5),
                }
            )

    if save_fold_checkpoints and fold_state_dicts:
        base_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mode": mode,
                "exp_id": exp_id,
                "dataset": dataset_name,
                "variant": variant_id,
                "model_name": canon_model,
                "ablation_name": canon_abl,
                "seed": int(seed),
                "use_ranking": bool(use_ranking),
                "use_platt": bool(use_platt),
                "cv_mean_mcc": float(fold_mean["MCC"]),
                "fold_state_dicts": fold_state_dicts,
            },
            folds_ckpt_path,
        )

    if variant_id == "full_model" and fold_state_dicts:
        best_f = max(range(1, 6), key=lambda f_i: ordered_fold_metrics[f_i - 1]["MCC"])
        _maybe_save_best_checkpoints(
            ckpt_dir=base_ckpt_dir,
            exp_id=exp_id,
            dataset_name=dataset_name,
            variant_id=variant_id,
            seed=seed,
            mode=mode,
            n_params=trainable_params,
            fold_mean_mcc=fold_mean["MCC"],
            best_fold_idx=best_f,
            best_fold_mcc=ordered_fold_metrics[best_f - 1]["MCC"],
            best_fold_state_dict=fold_state_dicts[best_f],
            fold_state_dicts=fold_state_dicts,
        )

    result_payload = {
        "exp_id": exp_id,
        "dataset": dataset_name,
        "variant": variant_id,
        "display_name": display_name,
        "category": category,
        "model_name": canon_model,
        "ablation_name": canon_abl,
        "use_ranking": bool(use_ranking),
        "use_platt": bool(use_platt),
        "seed": int(seed),
        "mode": mode,
        "epochs_configured": int(eff_epochs),
        "batch_size": int(eff_bs),
        "lr": float(eff_lr),
        "weight_decay": float(eff_wd),
        "num_parameters": int(n_params),
        "trainable_parameters": int(trainable_params),
        "optimizer_audit": opt_audit,
        "runtime_seconds": round(float(total_runtime), 2),
        "mean_fold_seconds": round(float(total_runtime / 5.0), 2),
        "fold_metrics": ordered_fold_metrics,
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "oof_metrics": oof_metrics,
        "oof_strata_metrics": oof_strata_metrics,
        "oof_npz_file": f"oof/{exp_id}.npz",
        "learning_curve": agg_curve,
        "ablation_spec_version": spec_version,
    }

    tmp_json = runs_dir / f"{exp_id}.json.tmp"
    tmp_json.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    os.replace(tmp_json, out_json)
    if partial_pt.is_file():
        partial_pt.unlink()

    print(
        f"[DONE] {exp_id} ({total_runtime:.1f}s) | 5-Fold Mean: "
        f"MCC={fold_mean['MCC']:.4f}±{fold_std['MCC']:.4f} | "
        f"AUROC={fold_mean['AUROC']:.4f}±{fold_std['AUROC']:.4f} | "
        f"F1={fold_mean['F1']:.4f} | FDR={fold_mean['FDR']:.4f}",
        flush=True,
    )
    return result_payload


def extract_toxinpred3_features(bundle: Dict[str, Any]) -> np.ndarray:
    """
    ToxinPred 3.0 feature vector (Rathore et al., Comput. Biol. Med. 2024):
      - 420-D AAC + DPC sequence composition (`fegs_global`)
      - 23-D global physicochemical summary (mean/std/max of 6D physico + length + Cys count/frac + KRH count/frac)
    Total: 443-D float32 feature matrix `[N, 443]` (without ESM-2 embeddings).
    """
    mask = bundle["mask"].bool()
    phys = bundle["physico_6d"].float()
    fegs = bundle["fegs_global"].float().cpu().numpy()
    seqs = bundle["sequences"]
    N = len(seqs)

    m_f = mask.unsqueeze(-1).float()
    denom = m_f.sum(dim=1).clamp(min=1.0)
    p_mean = ((phys * m_f).sum(dim=1) / denom).cpu().numpy()
    p_var = (((phys - torch.from_numpy(p_mean).unsqueeze(1)).square() * m_f).sum(dim=1) / denom).clamp(min=0.0)
    p_std = p_var.sqrt().cpu().numpy()
    p_max = phys.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values.cpu().numpy()

    scalars = np.zeros((N, 5), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = max(len(s), 1)
        cys = s.count("C")
        krh = sum(s.count(ch) for ch in "KRH")
        scalars[i] = [L / 50.0, float(cys), cys / float(L), float(krh), krh / float(L)]

    X = np.concatenate([fegs, p_mean, p_std, p_max, scalars], axis=1).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def run_toxinpred3_et_cv(
    dataset_name: str,
    seed: int = 42,
    mode: str = "full",
    data_dir: Optional[Path | str] = None,
    results_dir: Optional[Path | str] = None,
    ckpt_dir: Optional[Path | str] = None,
    skip_existing: bool = True,
    force_rerun: bool = False,
    save_fold_checkpoints: bool = False,
) -> Dict[str, Any]:
    """Run 5-fold CV for the ToxinPred 3.0 ExtraTrees baseline (443-D features)."""
    base_data_dir = Path(data_dir) if data_dir is not None else (
        SCRIPT_DIR / ("data_dry_run" if mode == "dry-run" else "data")
    )
    base_res_dir = Path(results_dir) if results_dir is not None else (
        SCRIPT_DIR / ("results_dry_run" if mode == "dry-run" else "results")
    )
    base_ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else (SCRIPT_DIR / "checkpoints")

    variant_id = "ToxinPred3_ET"
    exp_id = f"{dataset_name}__{variant_id}__seed{seed}"
    runs_dir = base_res_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_json = runs_dir / f"{exp_id}.json"
    folds_pkl_path = base_ckpt_dir / f"folds__{exp_id}.pkl"
    spec_version = "topotox_v1"

    if skip_existing and not force_rerun and out_json.is_file():
        try:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            ckpt_ok = (not save_fold_checkpoints) or folds_pkl_path.is_file()
            if (
                cached.get("mode") == mode
                and cached.get("ablation_spec_version") == spec_version
                and len(cached.get("fold_metrics", [])) == 5
                and ckpt_ok
            ):
                print(
                    f"[RESUME-SKIP] {exp_id} already completed | "
                    f"MCC={cached['fold_mean']['MCC']:.4f} | AUROC={cached['fold_mean']['AUROC']:.4f}",
                    flush=True,
                )
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    bundle = load_benchmark_bundle(data_dir=base_data_dir)
    X_all = extract_toxinpred3_features(bundle)
    y_all = bundle["labels"].cpu().numpy().astype(np.int64)
    cys_all = bundle["cysteines"].cpu().numpy().astype(np.int64)
    len_all = bundle["lengths"].cpu().numpy().astype(np.int64)
    folds_spec = bundle["splits"][dataset_name]["folds"]

    n_trees = 40 if mode == "dry-run" else 500
    oof_probs = np.full(len(y_all), np.nan, dtype=np.float64)
    oof_folds = np.zeros(len(y_all), dtype=np.int64)
    fold_models: Dict[int, Any] = {}
    ordered_fold_metrics: List[Dict[str, Any]] = []

    print(
        f"\n[TRAIN-ET] {exp_id} (ToxinPred3_ET, 443-D) | mode={mode} | n_estimators={n_trees}",
        flush=True,
    )
    for fd in folds_spec:
        f_idx = int(fd["fold"])
        tr_idx = np.asarray(fd["train"], dtype=np.int64)
        va_idx = np.asarray(fd.get("val", fd.get("validation", [])), dtype=np.int64)
        te_idx = np.asarray(fd["test"], dtype=np.int64)
        tr_fit_idx = np.concatenate([tr_idx, va_idx])
        ft0 = time.perf_counter()
        clf = ExtraTreesClassifier(
            n_estimators=n_trees,
            max_features="sqrt",
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=int(seed) * 10 + f_idx,
        )
        clf.fit(X_all[tr_fit_idx], y_all[tr_fit_idx])
        probs_te = clf.predict_proba(X_all[te_idx])[:, 1]
        oof_probs[te_idx] = probs_te
        oof_folds[te_idx] = f_idx
        if save_fold_checkpoints:
            fold_models[f_idx] = clf
        tm = calculate_metrics(y_all[te_idx], probs_te, threshold=0.5)
        f_sec = time.perf_counter() - ft0
        ordered_fold_metrics.append({"fold": f_idx, "fold_seconds": round(float(f_sec), 2), **tm})
        print(f"  Fold {f_idx}/5 ({f_sec:.1f}s) | MCC={tm['MCC']:.4f} | AUROC={tm['AUROC']:.4f} | F1={tm['F1']:.4f}", flush=True)

    if save_fold_checkpoints and fold_models:
        base_ckpt_dir.mkdir(parents=True, exist_ok=True)
        with open(folds_pkl_path, "wb") as fh:
            pickle.dump({"dataset": dataset_name, "seed": int(seed), "fold_models": fold_models}, fh)

    metric_keys = [
        "Sensitivity", "Specificity", "FDR", "Accuracy", "F1", "MCC",
        "AUROC", "AUPRC", "Brier", "ECE", "FPR", "NLL",
    ]
    fold_mean = {k: float(np.mean([fm[k] for fm in ordered_fold_metrics])) for k in metric_keys}
    fold_std = {k: float(np.std([fm[k] for fm in ordered_fold_metrics], ddof=1)) for k in metric_keys}
    oof_metrics = calculate_metrics(y_all, oof_probs, threshold=0.5)

    strata_masks = {
        "C0": cys_all == 0,
        "C1_2": (cys_all >= 1) & (cys_all <= 2),
        "C3plus": cys_all >= 3,
        "len_13_20": len_all <= 20,
        "len_21_35": (len_all >= 21) & (len_all <= 35),
        "len_36_50": len_all >= 36,
    }
    oof_strata_metrics = {
        s_name: {"count": int(np.sum(s_mask)), **calculate_metrics(y_all[s_mask], oof_probs[s_mask], threshold=0.5)}
        for s_name, s_mask in strata_masks.items()
        if int(np.sum(s_mask)) >= 2
    }

    oof_dir = base_res_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        oof_dir / f"{exp_id}.npz",
        oof_probs=oof_probs.astype(np.float64),
        oof_labels=y_all,
        oof_folds=oof_folds,
        oof_cysteines=cys_all,
        oof_lengths=len_all,
    )

    total_runtime = time.perf_counter() - t0
    payload = {
        "exp_id": exp_id,
        "dataset": dataset_name,
        "variant": variant_id,
        "display_name": "ToxinPred3_ET",
        "category": "baseline",
        "model_name": "ToxinPred3_ET",
        "ablation_name": None,
        "use_ranking": False,
        "use_platt": False,
        "seed": int(seed),
        "mode": mode,
        "n_estimators": int(n_trees),
        "num_parameters": 0,
        "trainable_parameters": 0,
        "runtime_seconds": round(float(total_runtime), 2),
        "fold_metrics": ordered_fold_metrics,
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "oof_metrics": oof_metrics,
        "oof_strata_metrics": oof_strata_metrics,
        "oof_npz_file": f"oof/{exp_id}.npz",
        "ablation_spec_version": spec_version,
    }
    tmp_json = runs_dir / f"{exp_id}.json.tmp"
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_json, out_json)
    print(f"[DONE-ET] {exp_id} ({total_runtime:.1f}s) | MCC={fold_mean['MCC']:.4f}±{fold_std['MCC']:.4f} | AUROC={fold_mean['AUROC']:.4f}", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TopoTox or baseline models via 5-fold cross-validation.")
    p.add_argument("--dataset", default="peptitox_5fold", choices=["peptitox_5fold", "peptitox_edit80", "peptitox_edit50"])
    p.add_argument("--model", default="TopoTox")
    p.add_argument("--ablation", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", choices=["full", "dry-run"], default="full")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--results-dir", type=str, default=None)
    p.add_argument("--ckpt-dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--force-rerun", action="store_true")
    p.add_argument("--use-ranking", action="store_true", help="Enable cysteine/length-matched pairwise margin ranking loss.")
    p.add_argument("--use-platt", action="store_true", help="Enable inner-validation L2-regularized Platt probability calibration.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    eff_epochs = 2 if (args.mode == "dry-run" and args.epochs == 100) else args.epochs
    if args.model == "ToxinPred3_ET":
        run_toxinpred3_et_cv(
            dataset_name=args.dataset,
            seed=args.seed,
            mode=args.mode,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            ckpt_dir=args.ckpt_dir,
            skip_existing=args.skip_existing,
            force_rerun=args.force_rerun,
        )
    else:
        run_cv_experiment(
            dataset_name=args.dataset,
            model_name=args.model,
            ablation_name=args.ablation,
            seed=args.seed,
            mode=args.mode,
            epochs=eff_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            ckpt_dir=args.ckpt_dir,
            device_str=args.device,
            num_workers=args.num_workers,
            use_amp=args.amp,
            skip_existing=args.skip_existing,
            force_rerun=args.force_rerun,
            use_ranking_override=args.use_ranking,
            use_platt_override=args.use_platt,
        )


if __name__ == "__main__":
    main()

