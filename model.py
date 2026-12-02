#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch implementation of TopoTox and competing peptide toxicity baselines.

Includes:
  - TopoTox (TopoPeptiMamba3D): local evolutionary and 5-atom SE(3)-invariant
    geometry encoders, four-way covalent and 3D functional-surface trajectories,
    horizon-calibrated scalar recurrence, SO(3)-equivariant side-chain dipole
    scan, selective toxicophore readout, and controlled ablation switches.
  - Pure-PyTorch baseline implementations: PeptiTox, GCN, ChebConv, GraphSAGE,
    GAT, ToxIBTL, CAPTP, ToxMSRC, StrucToxNet, and ToxMamba.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import types
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Biophysical residue priors (1..20 match CANONICAL_AA; 0 is PAD)
# Columns: [Eisenberg hydrophobicity, net charge pH 7.4, cationic, anionic, aromatic, cysteine]
_PHYSICO_RAW = [
    [0.00, 0.0, 0.0, 0.0, 0.0, 0.0],    # 0: PAD / X
    [0.62, 0.0, 0.0, 0.0, 0.0, 0.0],    # 1: A
    [0.29, 0.0, 0.0, 0.0, 0.0, 1.0],    # 2: C
    [-0.90, -1.0, 0.0, 1.0, 0.0, 0.0],  # 3: D
    [-0.74, -1.0, 0.0, 1.0, 0.0, 0.0],  # 4: E
    [1.19, 0.0, 0.0, 0.0, 1.0, 0.0],    # 5: F
    [0.48, 0.0, 0.0, 0.0, 0.0, 0.0],    # 6: G
    [-0.40, 0.1, 1.0, 0.0, 0.0, 0.0],   # 7: H
    [1.38, 0.0, 0.0, 0.0, 0.0, 0.0],    # 8: I
    [-1.50, 1.0, 1.0, 0.0, 0.0, 0.0],   # 9: K
    [1.06, 0.0, 0.0, 0.0, 0.0, 0.0],    # 10: L
    [0.64, 0.0, 0.0, 0.0, 0.0, 0.0],    # 11: M
    [-0.78, 0.0, 0.0, 0.0, 0.0, 0.0],   # 12: N
    [0.12, 0.0, 0.0, 0.0, 0.0, 0.0],    # 13: P
    [-0.85, 0.0, 0.0, 0.0, 0.0, 0.0],   # 14: Q
    [-2.53, 1.0, 1.0, 0.0, 0.0, 0.0],   # 15: R
    [-0.18, 0.0, 0.0, 0.0, 0.0, 0.0],   # 16: S
    [-0.05, 0.0, 0.0, 0.0, 0.0, 0.0],   # 17: T
    [1.08, 0.0, 0.0, 0.0, 0.0, 0.0],    # 18: V
    [0.81, 0.0, 0.0, 0.0, 1.0, 0.0],    # 19: W
    [0.26, 0.0, 0.0, 0.0, 1.0, 0.0],    # 20: Y
]

STEP_FEAT_DIM = 16
LOCAL_GEO_DIM = 64
MAX_SEQ_LEN = 50


def safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(x.square().sum(dim=dim, keepdim=keepdim) + eps)


def safe_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return x / safe_norm(x, dim=dim, keepdim=True, eps=eps)


def rbf_expand(d: torch.Tensor, d_min: float, d_max: float, n_bins: int) -> torch.Tensor:
    centers = torch.linspace(d_min, d_max, n_bins, device=d.device, dtype=d.dtype)
    width = (d_max - d_min) / max(n_bins - 1, 1)
    return torch.exp(-((d.unsqueeze(-1) - centers) / width).square())


def mark_no_weight_decay(param: nn.Parameter) -> nn.Parameter:
    param._no_weight_decay = True  # type: ignore[attr-defined]
    return param


def _run_depthwise_conv1d(conv: nn.Conv1d, x: torch.Tensor, causal_trim: bool = False) -> torch.Tensor:
    """Depthwise 1D convolution with vectorized tap accumulation on CPU."""
    L = x.size(-1)
    if x.is_cuda:
        out = conv(x)
        return out[..., :L] if causal_trim else out
    k = conv.kernel_size[0]
    if causal_trim:
        xp = F.pad(x, (k - 1, 0))
    else:
        pad = conv.padding[0]
        xp = F.pad(x, (pad, pad)) if pad > 0 else x
    w = conv.weight[:, 0, :]
    out = sum(xp[:, :, j : j + L] * w[:, j : j + 1] for j in range(k))
    if conv.bias is not None:
        out = out + conv.bias[:, None]
    return out


# Local SO(3) frames, 64-D residue geometry, and 4-way trajectories

def center_valid_coordinates(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Center valid coordinates on the per-peptide C_alpha centroid."""
    m_f = mask.unsqueeze(-1).to(X.dtype)
    ca_mean = (X[:, :, 1, :] * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (X - ca_mean.unsqueeze(2)) * m_f.unsqueeze(-1)


def compute_local_frames_and_sidechains(
    X: torch.Tensor, mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct right-handed SO(3)-equivariant backbone frames and outward side-chain vectors."""
    m_f = mask.unsqueeze(-1).to(X.dtype)
    u_nc = safe_normalize(X[:, :, 1] - X[:, :, 0], dim=-1)
    v_cc = safe_normalize(X[:, :, 2] - X[:, :, 1], dim=-1)
    b_vec = safe_normalize(u_nc - v_cc, dim=-1)
    n_vec = safe_normalize(torch.linalg.cross(u_nc, v_cc, dim=-1), dim=-1)
    local_frame = torch.stack(
        [b_vec, n_vec, torch.linalg.cross(b_vec, n_vec, dim=-1)], dim=-1
    ) * m_f.unsqueeze(-1)

    sc_vec = X[:, :, 4] - X[:, :, 1]
    sc_len = safe_norm(sc_vec, dim=-1, keepdim=True)

    # Virtual C_beta direction from (N, Ca, C) for Glycine (sc_len <= 0.2 A)
    a_cb = safe_normalize(torch.linalg.cross(u_nc, v_cc, dim=-1), dim=-1)
    virt_cb = safe_normalize(-0.58273431 * a_cb + 0.56802827 * u_nc - 0.54067466 * v_cc, dim=-1)
    v_side = torch.where(sc_len > 0.2, safe_normalize(sc_vec, dim=-1), virt_cb) * m_f

    anchor = (X[:, :, 1] + sc_len.clamp(min=2.8) * v_side) * m_f
    return local_frame, v_side, anchor


def _backbone_angles_batched(X: torch.Tensor, mask: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute 12-D SE(3)-invariant backbone dihedral and bond angle phasors."""
    B, L, _, _ = X.shape
    atom_mask = mask.repeat_interleave(3, dim=1)
    coords = X[:, :, :3, :].reshape(B, 3 * L, 3)

    if 3 * L < 4:
        return X.new_zeros(B, L, 12)

    dX = coords[:, 1:] - coords[:, :-1]
    U = safe_normalize(dX, dim=-1, eps=eps)
    u_2, u_1, u_0 = U[:, :-2], U[:, 1:-1], U[:, 2:]

    n_2 = safe_normalize(torch.linalg.cross(u_2, u_1, dim=-1), dim=-1, eps=eps)
    n_1 = safe_normalize(torch.linalg.cross(u_1, u_0, dim=-1), dim=-1, eps=eps)

    y_dih = (torch.linalg.cross(n_2, n_1, dim=-1) * u_1).sum(dim=-1)
    x_dih = (n_2 * n_1).sum(dim=-1)
    dih = torch.atan2(y_dih, x_dih + eps)
    valid_4 = atom_mask[:, :-3] & atom_mask[:, 1:-2] & atom_mask[:, 2:-1] & atom_mask[:, 3:]

    dih = F.pad(dih, (1, 2), value=0.0).reshape(B, L, 3)
    v_dih = F.pad(valid_4, (1, 2), value=False).reshape(B, L, 3)
    dih_feat = torch.cat([torch.cos(dih) * v_dih, torch.sin(dih) * v_dih], dim=-1)

    cos_b = (-u_2 * u_1).sum(dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    bond = F.pad(torch.acos(cos_b), (1, 2), value=0.0).reshape(B, L, 3)
    v_bond = F.pad(valid_4, (1, 2), value=False).reshape(B, L, 3)
    bond_feat = torch.cat([torch.cos(bond) * v_bond, torch.sin(bond) * v_bond], dim=-1)

    return (torch.cat([dih_feat, bond_feat], dim=-1) * mask.unsqueeze(-1)).to(X.dtype)


def extract_local_3d_geometry(
    X: torch.Tensor,
    mask: torch.Tensor,
    no_frame_angles: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract residue-local 64-D SE(3)-invariant geometry and local SO(3) frames."""
    X = center_valid_coordinates(X, mask)
    m_float = mask.unsqueeze(-1).to(X.dtype)
    local_frame, v_side, anchor = compute_local_frames_and_sidechains(X, mask)

    atoms = [X[:, :, i] for i in range(5)]
    intra_pairs = [
        (1, 0), (1, 2), (1, 3), (0, 2), (0, 3),
        (3, 2), (4, 0), (4, 1), (4, 2), (4, 3),
    ]
    f_intra = torch.cat(
        [rbf_expand(safe_norm(atoms[a] - atoms[b], dim=-1), 0.5, 7.5, 4) for a, b in intra_pairs],
        dim=-1,
    ) * m_float

    if no_frame_angles:
        f_ang = X.new_zeros(X.size(0), X.size(1), 12)
        f_dir = X.new_zeros(X.size(0), X.size(1), 12)
    else:
        f_ang = _backbone_angles_batched(X, mask)
        rel_intra = X[:, :, [0, 2, 3, 4], :] - X[:, :, 1:2, :]
        unit_intra = safe_normalize(rel_intra, dim=-1)
        f_dir = torch.matmul(unit_intra, local_frame).reshape(X.size(0), X.size(1), 12) * m_float

    geo_local = torch.cat([f_ang, f_intra, f_dir], dim=-1) * m_float  # [B, L, 64]
    return geo_local, local_frame, v_side, anchor


@torch.no_grad()
def build_3d_topologies(
    X: Optional[torch.Tensor],
    mask: torch.Tensor,
    scan_topology: str = "topo_4way",
    local_frame: Optional[torch.Tensor] = None,
    v_side: Optional[torch.Tensor] = None,
    anchor: Optional[torch.Tensor] = None,
    return_raw_step_dist: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Construct 4 valid-prefix scan permutations and 16-D SE(3)-invariant step-transition features."""
    B, L = mask.shape
    device = mask.device
    lengths = mask.sum(dim=1)
    idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)

    fwd_1d = idx.clone()
    rev_pos = (lengths.unsqueeze(1) - 1 - idx).clamp(min=0)
    rev_1d = torch.where(mask, rev_pos, idx)

    if X is not None and (anchor is None or v_side is None or local_frame is None):
        Xc = center_valid_coordinates(X, mask)
        local_frame, v_side, anchor = compute_local_frames_and_sidechains(Xc, mask)

    if X is not None and anchor is not None:
        diff = anchor.unsqueeze(2) - anchor.unsqueeze(1)
        D_anchor = torch.linalg.vector_norm(diff, dim=-1)
    else:
        D_anchor = None

    if X is None or D_anchor is None or scan_topology in ("bi_1d", "causal_1d"):
        out_3d = fwd_1d
        in_3d = rev_1d
    else:
        pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1)
        dist_sum = D_anchor.masked_fill(~pair_valid, 0.0).sum(dim=-1)
        dist_sum = dist_sum.masked_fill(~mask, float("inf"))
        curr = dist_sum.argmin(dim=-1)

        visited = ~mask.clone()
        order_list = []
        batch_arange = torch.arange(B, device=device)

        for t in range(L):
            active = t < lengths
            chosen = torch.where(active, curr, torch.full_like(curr, t))
            order_list.append(chosen)
            visited[batch_arange, chosen] = True
            if t + 1 < L:
                d_next = D_anchor[batch_arange, chosen].masked_fill(visited, float("inf"))
                curr = d_next.argmin(dim=-1)

        out_3d = torch.stack(order_list, dim=1)
        in_3d = torch.gather(out_3d, 1, rev_1d)

    if scan_topology == "topo_4way":
        perms = torch.stack([fwd_1d, rev_1d, out_3d, in_3d], dim=1)
    elif scan_topology == "bi_1d":
        perms = torch.stack([fwd_1d, rev_1d, fwd_1d, rev_1d], dim=1)
    elif scan_topology == "causal_1d":
        perms = torch.stack([fwd_1d, fwd_1d, fwd_1d, fwd_1d], dim=1)
    elif scan_topology == "spatial_3d_only":
        perms = torch.stack([out_3d, in_3d, out_3d, in_3d], dim=1)
    else:
        raise ValueError(f"Unknown scan_topology: {scan_topology}")

    inv_perms = torch.empty_like(perms)
    inv_perms.scatter_(2, perms, idx.unsqueeze(1).expand_as(perms))

    valid_step = mask.unsqueeze(1)  # [B, 1, L]
    raw_step_dist = torch.zeros(B, 4, L, device=device, dtype=torch.float32)

    if X is not None and anchor is not None and v_side is not None and local_frame is not None and L > 1:
        p_exp = anchor.unsqueeze(1).expand(B, 4, L, 3)
        v_exp = v_side.unsqueeze(1).expand(B, 4, L, 3)
        R_exp = local_frame.unsqueeze(1).expand(B, 4, L, 3, 3)

        p_perm = torch.gather(p_exp, 2, perms.unsqueeze(-1).expand(B, 4, L, 3))
        v_perm = torch.gather(v_exp, 2, perms.unsqueeze(-1).expand(B, 4, L, 3))
        R_perm = torch.gather(R_exp, 2, perms[:, :, :, None, None].expand(B, 4, L, 3, 3))

        dp = p_perm[:, :, 1:] - p_perm[:, :, :-1]
        step_d = safe_norm(dp, dim=-1)
        raw_step_dist[:, :, 1:] = step_d * valid_step[:, :, 1:].float()

        unit_dp = safe_normalize(dp, dim=-1)
        rel_dir = torch.matmul(unit_dp.unsqueeze(-2), R_perm[:, :, 1:]).squeeze(-2)
        face_cos = (v_perm[:, :, 1:] * v_perm[:, :, :-1]).sum(dim=-1, keepdim=True)
        frame_cos = (R_perm[:, :, 1:] * R_perm[:, :, :-1]).sum(dim=(-1, -2)).unsqueeze(-1) / 3.0

        seq_jump = (perms[:, :, 1:] - perms[:, :, :-1]).float()
        abs_jump = seq_jump.abs()
        jump_feat = torch.stack(
            [
                torch.tanh(seq_jump / 8.0),
                (abs_jump / 50.0).clamp(max=1.0),
                ((abs_jump >= 3.0) & (step_d < 7.5)).float(),
            ],
            dim=-1,
        )

        rbf_d = rbf_expand(step_d, 0.0, 15.0, 7)
        dist_scale = (step_d / 5.5).clamp(min=0.5, max=3.0).unsqueeze(-1)
        trans = torch.cat([dist_scale, rbf_d, face_cos, rel_dir, frame_cos, jump_feat], dim=-1)
        step_feat = F.pad(trans, (0, 0, 1, 0), value=0.0)
        step_feat[:, :, 0, 0] = 1.0
        step_feat = step_feat * valid_step.unsqueeze(-1).float()
    else:
        step_feat = torch.zeros(B, 4, L, STEP_FEAT_DIM, device=device, dtype=torch.float32)
        step_feat[:, :, :, 0] = valid_step.float()
        if L > 1:
            seq_jump = (perms[:, :, 1:] - perms[:, :, :-1]).float()
            jf = torch.stack([torch.tanh(seq_jump / 8.0), (seq_jump.abs() / 50.0).clamp(max=1.0)], dim=-1)
            step_feat[:, :, 1:, 13:15] = jf * valid_step[:, :, 1:].unsqueeze(-1).float()

    if return_raw_step_dist:
        return perms, inv_perms, step_feat, raw_step_dist
    return perms, inv_perms, step_feat


# CUDA selective scan loader and equivariant dipole scan

_CACHED_CUDA_SCAN_PROBED = False
_CUDA_SELECTIVE_SCAN_FN = None


def _get_cuda_selective_scan():
    """
    Safely loads `mamba_ssm.ops.selective_scan_interface.selective_scan_fn` on CUDA hosts.
    If top-level `mamba_ssm/__init__.py` raises an import error (e.g. broken optional TileLang/Mamba3
    submodules in some server conda environments), bypasses `__init__.py` via lightweight package stub
    and imports `selective_scan_interface` directly; falls back to `None` if unavailable.
    """
    global _CACHED_CUDA_SCAN_PROBED, _CUDA_SELECTIVE_SCAN_FN
    if _CACHED_CUDA_SCAN_PROBED:
        return _CUDA_SELECTIVE_SCAN_FN
    _CACHED_CUDA_SCAN_PROBED = True

    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn  # type: ignore
        _CUDA_SELECTIVE_SCAN_FN = selective_scan_fn
        return _CUDA_SELECTIVE_SCAN_FN
    except Exception:
        pass

    try:
        spec = importlib.util.find_spec("mamba_ssm")
        if spec is not None and spec.submodule_search_locations:
            pkg = types.ModuleType("mamba_ssm")
            pkg.__path__ = list(spec.submodule_search_locations)
            sys.modules["mamba_ssm"] = pkg
            mod = importlib.import_module("mamba_ssm.ops.selective_scan_interface")
            _CUDA_SELECTIVE_SCAN_FN = getattr(mod, "selective_scan_fn", None)
    except Exception:
        _CUDA_SELECTIVE_SCAN_FN = None
    return _CUDA_SELECTIVE_SCAN_FN


def _selective_scan_pytorch(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_vec: torch.Tensor,
) -> torch.Tensor:
    """FP32 grouped selective scan matching mamba_ssm's selective_scan_fn."""
    B, D_in, L = u.shape
    G, N = B_mat.shape[1], B_mat.shape[2]
    d_head = D_in // G

    u_f = u.float().view(B, G, d_head, L)
    dt_f = delta.float().view(B, G, d_head, L)
    A_f = A.float().view(G, d_head, N)
    B_f = B_mat.float()
    C_f = C_mat.float()
    D_f = D_vec.float().view(1, G, d_head)

    state = u_f.new_zeros(B, G, d_head, N)
    outs = []
    for t in range(L):
        dt_t = dt_f[:, :, :, t].unsqueeze(-1)
        dA = torch.exp(dt_t * A_f.unsqueeze(0))
        dBu = dt_t * u_f[:, :, :, t].unsqueeze(-1) * B_f[:, :, None, :, t]
        state = dA * state + dBu
        y_t = (state * C_f[:, :, None, :, t]).sum(dim=-1) + D_f * u_f[:, :, :, t]
        outs.append(y_t)
    return torch.stack(outs, dim=-1).reshape(B, D_in, L).to(u.dtype)


def _equivariant_dipole_scan(
    q_weights: torch.Tensor,
    decay_logits: torch.Tensor,
    v_side_perm: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scan SO(3)-equivariant 3D side-chain dipole moments and extract 12-D SE(3) invariants."""
    B, G, L, K = q_weights.shape
    alpha = torch.sigmoid(decay_logits.float())
    m_f = valid_mask[:, None, :, None].float()
    vec_in = (q_weights.float() * m_f).unsqueeze(-1) * v_side_perm.float().unsqueeze(-2)

    dipole = vec_in.new_zeros(B, G, K, 3)
    mu_list = []
    for t in range(L):
        a_t = alpha[:, :, t, :].unsqueeze(-1)
        v_t = m_f[:, :, t, :].unsqueeze(-1)
        dipole = torch.where(v_t > 0.5, a_t * dipole + (1.0 - a_t) * vec_in[:, :, t], dipole)
        mu_list.append(dipole)

    mu_traj = torch.stack(mu_list, dim=2)  # [B, 4, L, K, 3]
    mu_norm = safe_norm(mu_traj, dim=-1)   # [B, 4, L, K]
    mu_unit = safe_normalize(mu_traj, dim=-1)
    self_align = (mu_unit * v_side_perm.float().unsqueeze(-2)).sum(dim=-1)
    mu_rolled = torch.roll(mu_unit, shifts=1, dims=-2)
    opp_cos = -(mu_unit * mu_rolled).sum(dim=-1)

    out = (torch.cat([mu_norm, self_align, opp_cos], dim=-1) * m_f).to(q_weights.dtype)
    return out, (opp_cos * m_f).mean(dim=-1), (mu_norm * m_f).mean(dim=-1)


class TopoMambaMixer(nn.Module):
    """Four-way multi-topology scalar and equivariant-dipole selective SSM."""

    N_HEADS = 4
    N_DIPOLES = 4

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: int = 2,
        dropout: float = 0.15,
        use_geo_dt: bool = True,
        use_dipole_scan: bool = True,
        dt_init_range: Tuple[float, float] = (0.03, 0.35),
        skip_cov_conv1d: bool = False,
        active_head_mask: Tuple[int, int, int, int] = (1, 1, 1, 1),
        backend: str = "auto",
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        if self.d_inner % self.N_HEADS != 0:
            raise ValueError(f"d_inner ({self.d_inner}) must be divisible by {self.N_HEADS}")
        self.d_head = self.d_inner // self.N_HEADS
        self.dt_rank = max(math.ceil(d_model / 16), 8)
        self.use_geo_dt = use_geo_dt
        self.use_dipole_scan = use_dipole_scan
        self.dt_init_range = dt_init_range
        self.skip_cov_conv1d = bool(skip_cov_conv1d)
        self.active_head_mask = tuple(int(v) for v in active_head_mask)
        self.backend = backend

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv // 2,
        )

        self.x_proj_weight = nn.Parameter(
            torch.empty(self.N_HEADS, self.dt_rank + 2 * d_state, self.d_head)
        )
        nn.init.xavier_uniform_(self.x_proj_weight)

        self.dt_proj_weight = nn.Parameter(torch.empty(self.N_HEADS, self.d_head, self.dt_rank))
        self.dt_proj_bias = mark_no_weight_decay(nn.Parameter(torch.empty(self.N_HEADS, self.d_head)))
        bound = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj_weight, -bound, bound)

        dt_min, dt_max = float(dt_init_range[0]), float(dt_init_range[1])
        dt_init = torch.exp(
            torch.rand(self.N_HEADS, self.d_head) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        with torch.no_grad():
            self.dt_proj_bias.copy_(dt_init + torch.log(-torch.expm1(-dt_init)))

        if use_geo_dt:
            self.geo_dt_norm = nn.LayerNorm(d_model)
            self.geo_to_dt = nn.Linear(d_model, self.N_HEADS * self.dt_rank, bias=False)
            nn.init.normal_(self.geo_to_dt.weight, mean=0.0, std=0.02)
            self.step_to_u = mark_no_weight_decay(
                nn.Parameter(torch.zeros(self.N_HEADS, self.d_head, STEP_FEAT_DIM))
            )
            self.step_to_dt = mark_no_weight_decay(
                nn.Parameter(torch.zeros(self.N_HEADS, self.d_head, STEP_FEAT_DIM))
            )
        else:
            self.geo_dt_norm = None
            self.geo_to_dt = None
            self.step_to_u = None
            self.step_to_dt = None

        if use_dipole_scan:
            self.dipole_proj = nn.Linear(self.d_head, 2 * self.N_DIPOLES)
            self.dipole_out = nn.Linear(3 * self.N_DIPOLES, self.d_head, bias=False)
            nn.init.normal_(self.dipole_out.weight, mean=0.0, std=0.02)
        else:
            self.dipole_proj = None
            self.dipole_out = None

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = mark_no_weight_decay(nn.Parameter(torch.log(A)))
        self.D = mark_no_weight_decay(nn.Parameter(0.25 * torch.ones(self.d_inner)))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.last_delta_head: Optional[torch.Tensor] = None
        self.last_dipole_opp_head: Optional[torch.Tensor] = None
        self.last_dipole_norm_head: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        perms: torch.Tensor,
        inv_perms: torch.Tensor,
        step_feat: torch.Tensor,
        geo_cond: Optional[torch.Tensor] = None,
        v_side: Optional[torch.Tensor] = None,
        record_diagnostics: bool = False,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        valid = mask.unsqueeze(-1)

        x_norm = self.norm(x).masked_fill(~valid, 0.0)
        u_raw, z = self.in_proj(x_norm).chunk(2, dim=-1)
        u_raw = u_raw.masked_fill(~valid, 0.0)
        z = z.masked_fill(~valid, 0.0)

        # 1. Pre-permute covalent depthwise convolution in sequence space [0 .. L_b - 1]
        if self.skip_cov_conv1d:
            u_cov = F.silu(u_raw.transpose(1, 2)).masked_fill(~mask.unsqueeze(1), 0.0)
        else:
            u_cov = F.silu(_run_depthwise_conv1d(self.conv1d, u_raw.transpose(1, 2), causal_trim=False))
            u_cov = u_cov.masked_fill(~mask.unsqueeze(1), 0.0)

        # 2. Permute each head into its covalent or 3D core-to-surface trajectory
        u_heads = u_cov.transpose(1, 2).view(B, L, self.N_HEADS, self.d_head).permute(0, 2, 1, 3)
        p_idx = perms.unsqueeze(-1).expand(B, self.N_HEADS, L, self.d_head)
        u_perm = torch.gather(u_heads, 2, p_idx)

        if self.use_geo_dt and self.step_to_u is not None:
            u_step = torch.einsum("bglk,gdk->bgld", step_feat.to(u_perm.dtype), self.step_to_u)
            u_perm = (u_perm + u_step) * mask[:, None, :, None].to(u_perm.dtype)

        u_h = u_perm.permute(0, 1, 3, 2)
        u_conv = u_h.reshape(B, self.d_inner, L)
        proj = torch.einsum("bgdl,gkd->bgkl", u_h, self.x_proj_weight)
        dt_rank_in, B_mat, C_mat = torch.split(proj, [self.dt_rank, self.d_state, self.d_state], dim=2)

        if self.use_geo_dt and geo_cond is not None and self.geo_dt_norm is not None and self.geo_to_dt is not None:
            g_norm = self.geo_dt_norm(geo_cond).masked_fill(~valid, 0.0)
            g_proj = self.geo_to_dt(g_norm).view(B, L, self.N_HEADS, self.dt_rank).permute(0, 2, 1, 3)
            g_perm = torch.gather(
                g_proj, 2, perms.unsqueeze(-1).expand(B, self.N_HEADS, L, self.dt_rank)
            ).permute(0, 1, 3, 2)
            dt_rank_in = dt_rank_in + g_perm

        dt_pre = torch.einsum("bgrl,gdr->bgdl", dt_rank_in, self.dt_proj_weight) + self.dt_proj_bias[None, :, :, None]
        if self.use_geo_dt and self.step_to_dt is not None:
            dt_step = torch.einsum("bglk,gdk->bgdl", step_feat.to(dt_pre.dtype), self.step_to_dt)
            dt_pre = dt_pre + dt_step

        delta = F.softplus(dt_pre.float())
        if self.use_geo_dt:
            dist_scale = step_feat[:, :, :, 0].float().clamp(min=0.5, max=3.0).unsqueeze(2)
            delta = delta * dist_scale
        delta = delta.clamp(min=1e-4, max=5.0).to(u_conv.dtype)

        if record_diagnostics:
            self.last_delta_head = (delta.detach().float().mean(dim=2) * mask.unsqueeze(1).float())
        else:
            self.last_delta_head = None

        delta_flat = delta.reshape(B, self.d_inner, L)
        B_mat = B_mat.masked_fill(~mask[:, None, None, :], 0.0).contiguous()
        C_mat = C_mat.masked_fill(~mask[:, None, None, :], 0.0).contiguous()
        A = -torch.exp(self.A_log.float())

        cuda_fn = _get_cuda_selective_scan() if (x.is_cuda and self.backend in ("auto", "official")) else None
        if cuda_fn is not None:
            y_flat = cuda_fn(
                u_conv.contiguous(),
                delta_flat.contiguous(),
                A,
                B_mat,
                C_mat,
                self.D.float(),
                z=None,
                delta_bias=None,
                delta_softplus=False,
            )
        else:
            y_flat = _selective_scan_pytorch(u_conv, delta_flat, A, B_mat, C_mat, self.D)

        y_perm = y_flat.view(B, self.N_HEADS, self.d_head, L).permute(0, 1, 3, 2)

        if self.use_dipole_scan and self.dipole_proj is not None and self.dipole_out is not None and v_side is not None:
            v_exp = v_side.unsqueeze(1).expand(B, self.N_HEADS, L, 3)
            v_perm = torch.gather(v_exp, 2, perms.unsqueeze(-1).expand(B, self.N_HEADS, L, 3))
            u_perm_post = u_h.permute(0, 1, 3, 2)
            q_w, dec_log = self.dipole_proj(u_perm_post).chunk(2, dim=-1)
            dip_inv, opp_mean, norm_mean = _equivariant_dipole_scan(q_w, dec_log, v_perm, mask)
            y_perm = y_perm + self.dipole_out(dip_inv)
            if record_diagnostics:
                self.last_dipole_opp_head = opp_mean.detach()
                self.last_dipole_norm_head = norm_mean.detach()
            else:
                self.last_dipole_opp_head = None
                self.last_dipole_norm_head = None
        else:
            self.last_dipole_opp_head = None
            self.last_dipole_norm_head = None

        inv_idx = inv_perms.unsqueeze(-1).expand(B, self.N_HEADS, L, self.d_head)
        y_aligned = torch.gather(y_perm, 2, inv_idx)
        if self.active_head_mask != (1, 1, 1, 1):
            h_mask = y_aligned.new_tensor(self.active_head_mask).view(1, self.N_HEADS, 1, 1)
            y_aligned = y_aligned * h_mask
        y_cat = y_aligned.permute(0, 2, 1, 3).reshape(B, L, self.d_inner)

        out = self.out_proj(y_cat * F.silu(z))
        return (x + self.drop(out)).masked_fill(~valid, 0.0)


class LocalMotifCNN(nn.Module):
    """Short-range covalent peptide-bond motif extractor (k=(1, 3))."""

    def __init__(self, d_model: int, kernels: Tuple[int, ...] = (1, 3), dropout: float = 0.15):
        super().__init__()
        if any(k < 1 or k % 2 == 0 for k in kernels):
            raise ValueError("LocalMotifCNN requires positive odd kernel sizes")
        self.norm = nn.LayerNorm(d_model)
        n_k = len(kernels)
        branch_dim = d_model // n_k
        rem = d_model - branch_dim * n_k
        widths = [branch_dim + (1 if i < rem else 0) for i in range(n_k)]
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2, groups=d_model, bias=False),
                    nn.Conv1d(d_model, w, kernel_size=1, bias=True),
                )
                for k, w in zip(kernels, widths)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, drop_path_prob: float = 0.0) -> torch.Tensor:
        valid = mask.unsqueeze(-1)
        h = self.norm(x).masked_fill(~valid, 0.0).transpose(1, 2)
        branches = [conv[1](_run_depthwise_conv1d(conv[0], h, causal_trim=False)) for conv in self.convs]
        cat = torch.cat(branches, dim=1).transpose(1, 2)
        cat = F.gelu(self.out_norm(cat.masked_fill(~valid, 0.0)))
        delta = self.drop(self.proj(cat))
        if self.training and drop_path_prob > 0.0:
            keep_p = 1.0 - drop_path_prob
            keep = (torch.rand(x.size(0), 1, 1, device=x.device) < keep_p).to(delta.dtype)
            delta = delta * keep / keep_p
        return (x + delta).masked_fill(~valid, 0.0)


class PositionwiseSwiGLU(nn.Module):
    """Per-residue SwiGLU feed-forward block."""

    def __init__(self, d_model: int, mult: float = 1.5, dropout: float = 0.15):
        super().__init__()
        d_ff = int(round(d_model * mult))
        self.norm = nn.LayerNorm(d_model)
        self.w_in = nn.Linear(d_model, 2 * d_ff)
        self.w_out = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1)
        u, v = self.w_in(self.norm(x).masked_fill(~valid, 0.0)).chunk(2, dim=-1)
        return (x + self.drop(self.w_out(F.silu(u) * v))).masked_fill(~valid, 0.0)


class TopoMambaBlock(nn.Module):
    """3D-topology state-space block with SwiGLU feed-forward layer."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: int = 2,
        dropout: float = 0.15,
        use_mamba: bool = True,
        use_geo_dt: bool = True,
         use_dipole_scan: bool = True,
        dt_init_range: Tuple[float, float] = (0.03, 0.35),
        skip_cov_conv1d: bool = False,
        active_head_mask: Tuple[int, int, int, int] = (1, 1, 1, 1),
        backend: str = "auto",
    ):
        super().__init__()
        self.mixer = (
            TopoMambaMixer(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                use_geo_dt=use_geo_dt,
                use_dipole_scan=use_dipole_scan,
                dt_init_range=dt_init_range,
                skip_cov_conv1d=skip_cov_conv1d,
                active_head_mask=active_head_mask,
                backend=backend,
            )
            if use_mamba
            else None
        )
        self.ffn = PositionwiseSwiGLU(d_model, mult=1.5, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        perms: torch.Tensor,
        inv_perms: torch.Tensor,
        step_feat: torch.Tensor,
        geo_cond: Optional[torch.Tensor] = None,
        v_side: Optional[torch.Tensor] = None,
        record_diagnostics: bool = False,
    ) -> torch.Tensor:
        if self.mixer is not None:
            h = self.mixer(
                h,
                mask,
                perms,
                inv_perms,
                step_feat,
                geo_cond=geo_cond,
                v_side=v_side,
                record_diagnostics=record_diagnostics,
            )
        return self.ffn(h, mask)


class SelectiveToxicophoreReadout(nn.Module):
    """Combines global masked mean pooling with 4-head toxicophore attention pooling."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.norm = nn.LayerNorm(d_model)
        self.attn_mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, n_heads),
        )
        self.head_proj = nn.Linear(n_heads * d_model, d_model)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        valid = mask.unsqueeze(-1).to(h.dtype)
        mean_pool = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        logits = self.attn_mlp(self.norm(h)).masked_fill(~mask.unsqueeze(-1), -1e9)
        weights = torch.softmax(logits, dim=1) * valid
        attn_heads = torch.einsum("blh,bld->bhd", weights, h).reshape(h.size(0), -1)
        attn_pool = self.head_proj(attn_heads)

        return torch.cat([mean_pool, attn_pool], dim=-1), weights.mean(dim=-1)


class TopoPeptiMamba3D(nn.Module):
    """
    TopoTox architecture (TopoPeptiMamba3D, 2,091,197 trainable parameters).
    """

    POLICY = "topo_peptimamba3d_4way_geodt_equidipole_unified_v2"

    def __init__(
        self,
        node_input_dim: int = 1280,
        hidden_dim: int = 192,
        mamba_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 3,
        mamba_expand: int = 2,
        dropout: float = 0.15,
        branch_drop: float = 0.10,
        esm_noise: float = 0.06,
        coord_noise: float = 0.04,
        use_mamba: bool = True,
        scan_topology: str = "topo_4way",
        use_geo_dt: bool = True,
        dt_init_range: Tuple[float, float] = (0.03, 0.35),
        use_cnn: bool = True,
        cnn_kernels: Tuple[int, ...] = (1, 3),
        use_amphipathic: bool = True,
        use_dipole_scan: Optional[bool] = None,
        use_physico_stem: Optional[bool] = None,
        no_frame_angles: bool = False,
        zero_step_feat: bool = False,
        use_modal_gate: bool = True,
        use_parallel_shortcut: bool = False,
        skip_cov_conv1d: bool = False,
        active_head_mask: Tuple[int, int, int, int] = (1, 1, 1, 1),
        track: str = "bi",
        pooling: str = "selective",
        mamba_backend: str = "auto",
    ):
        super().__init__()
        if track not in ("bi", "seq", "geo"):
            raise ValueError("track must be 'bi', 'seq', or 'geo'")
        if pooling not in ("selective", "mean"):
            raise ValueError("pooling must be 'selective' or 'mean'")

        self.node_input_dim = node_input_dim
        self.hidden_dim = hidden_dim
        self.mamba_layers = mamba_layers
        self.use_mamba = use_mamba
        self.scan_topology = scan_topology
        self.use_geo_dt = use_geo_dt
        self.dt_init_range = tuple(dt_init_range)
        self.use_cnn = use_cnn
        self.use_amphipathic = use_amphipathic
        self.use_dipole_scan = use_amphipathic if use_dipole_scan is None else bool(use_dipole_scan)
        self.use_physico_stem = use_amphipathic if use_physico_stem is None else bool(use_physico_stem)
        self.no_frame_angles = no_frame_angles
        self.zero_step_feat = zero_step_feat
        self.use_modal_gate = use_modal_gate
        self.use_parallel_shortcut = use_parallel_shortcut
        self.skip_cov_conv1d = bool(skip_cov_conv1d)
        self.active_head_mask = tuple(int(v) for v in active_head_mask)
        self.track = track
        self.pooling = pooling
        self.mamba_backend = mamba_backend
        self.esm_noise = esm_noise
        self.coord_noise = coord_noise
        self.branch_drop = branch_drop
        self.last_aux_loss: torch.Tensor | float = 0.0

        self.register_buffer(
            "physico_table", torch.tensor(_PHYSICO_RAW, dtype=torch.float32), persistent=False
        )

        # 1. Sequence + Physicochemical Stem (+ upstream LocalMotifCNN)
        if track in ("bi", "seq"):
            self.seq_stem = nn.Sequential(
                nn.Linear(node_input_dim + 6, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.local_motif_cnn = (
                LocalMotifCNN(hidden_dim, kernels=tuple(cnn_kernels), dropout=dropout)
                if use_cnn
                else None
            )
        else:
            self.seq_stem = None
            self.local_motif_cnn = None

        # 2. Local 3D intra-residue geometry stem
        if track in ("bi", "geo"):
            self.geo_stem = nn.Sequential(
                nn.Linear(LOCAL_GEO_DIM + 6, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.geo_stem = None

        # 3. Residue-wise Cross-Modal SwiGLU Gate
        if track == "bi" and use_modal_gate:
            self.modal_fusion = nn.Sequential(
                nn.Linear(2 * hidden_dim, 2 * hidden_dim),
                nn.Dropout(dropout),
            )
            self.modal_proj = nn.Linear(hidden_dim, hidden_dim)
            self.modal_norm = nn.LayerNorm(hidden_dim)
        elif track == "bi":
            self.modal_fusion = None
            self.modal_proj = None
            self.modal_norm = nn.LayerNorm(hidden_dim)
        else:
            self.modal_fusion = None
            self.modal_proj = None
            self.modal_norm = None

        # Parallel shortcut used only in the wo_module1 ablation
        if use_parallel_shortcut:
            self.parallel_shortcut = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
                nn.GELU(),
            )
        else:
            self.parallel_shortcut = None

        # 4. 3D topology state-space backbone
        eff_geo_dt = self.use_geo_dt and (track in ("bi", "geo"))
        eff_dipole = self.use_dipole_scan and (track in ("bi", "geo"))
        self.blocks = nn.ModuleList(
            [
                TopoMambaBlock(
                    d_model=hidden_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=mamba_expand,
                    dropout=dropout,
                    use_mamba=use_mamba,
                    use_geo_dt=eff_geo_dt,
                    use_dipole_scan=eff_dipole,
                    dt_init_range=self.dt_init_range,
                    skip_cov_conv1d=self.skip_cov_conv1d,
                    active_head_mask=self.active_head_mask,
                    backend=mamba_backend,
                )
                for _ in range(mamba_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        # 5. Readout & Classifier
        if pooling == "selective":
            self.readout = SelectiveToxicophoreReadout(hidden_dim, n_heads=4)
            clf_in = 2 * hidden_dim
        else:
            self.readout = None
            clf_in = hidden_dim

        self.classifier = nn.Sequential(
            nn.Linear(clf_in, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Cached detached tensors for interpretability analysis
        self.last_residue_importance: Optional[torch.Tensor] = None
        self.last_delta_mean: Optional[torch.Tensor] = None
        self.last_dipole_opp: Optional[torch.Tensor] = None
        self.last_dipole_norm: Optional[torch.Tensor] = None
        self.last_step_dist: Optional[torch.Tensor] = None
        self.last_perms: Optional[torch.Tensor] = None

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def _unpack_batch_or_tensor(
        self,
        batch_or_features: Dict[str, torch.Tensor] | torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        if isinstance(batch_or_features, dict):
            m = batch_or_features["mask"]
            esm = batch_or_features["esm_emb"] if self.track in ("bi", "seq") else None
            coords = batch_or_features["coords_5atom"] if self.track in ("bi", "geo") else None
            aa_ids = batch_or_features.get("aa_ids")
            return esm, coords, aa_ids, m

        if mask is None:
            raise ValueError("mask tensor is required when calling TopoPeptiMamba3D with raw feature tensor")
        features = batch_or_features
        B, L, C = features.shape
        d_esm = self.node_input_dim
        if self.track == "seq":
            esm = features[:, :, :d_esm]
            aa_ids = features[:, :, -1] if C in (d_esm + 1, d_esm + 16) else None
            return esm, None, aa_ids, mask
        if C == d_esm + 16:
            esm = features[:, :, :d_esm] if self.track == "bi" else None
            coords = features[:, :, d_esm : d_esm + 15].reshape(B, L, 5, 3)
            aa_ids = features[:, :, d_esm + 15]
            return esm, coords, aa_ids, mask
        if C == d_esm + 15:
            esm = features[:, :, :d_esm] if self.track == "bi" else None
            coords = features[:, :, d_esm : d_esm + 15].reshape(B, L, 5, 3)
            return esm, coords, None, mask
        raise ValueError(f"Unexpected raw feature width {C}")

    def _physico_embed(self, aa_ids: Optional[torch.Tensor], mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        B, L = mask.shape
        if not self.use_physico_stem or aa_ids is None:
            return torch.zeros(B, L, 6, device=mask.device, dtype=dtype)
        clamped = (aa_ids.long() * mask.long()).clamp(0, 20)
        return (self.physico_table[clamped] * mask.unsqueeze(-1).float()).to(dtype)

    def forward(
        self,
        batch_or_features: Dict[str, torch.Tensor] | torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        record_diagnostics: bool = False,
    ) -> torch.Tensor:
        esm, X, aa_ids, mask_t = self._unpack_batch_or_tensor(batch_or_features, mask)
        valid = mask_t.unsqueeze(-1)
        ref_dtype = esm.dtype if esm is not None else (X.dtype if X is not None else torch.float32)

        if self.training:
            if esm is not None and self.esm_noise > 0:
                esm = esm + self.esm_noise * torch.randn_like(esm) * valid.to(esm.dtype)
            if X is not None and self.coord_noise > 0:
                X = X + self.coord_noise * torch.randn_like(X) * valid.unsqueeze(-1).to(X.dtype)

        phys = self._physico_embed(aa_ids, mask_t, ref_dtype)

        # 1. Local 3D geometry & 4-way trajectory construction
        if self.track in ("bi", "geo") and X is not None and self.geo_stem is not None:
            geo_local, local_frame, v_side, anchor = extract_local_3d_geometry(
                X, mask_t, no_frame_angles=self.no_frame_angles
            )
            hg = self.geo_stem(torch.cat([geo_local, phys], dim=-1)).masked_fill(~valid, 0.0)
        else:
            hg = local_frame = v_side = anchor = None

        eff_topo = self.scan_topology if (X is not None and self.track != "seq") else "bi_1d"
        topo_out = build_3d_topologies(
            X if self.track != "seq" else None,
            mask_t,
            scan_topology=eff_topo,
            local_frame=local_frame,
            v_side=v_side,
            anchor=anchor,
            return_raw_step_dist=record_diagnostics,
        )
        if record_diagnostics:
            perms, inv_perms, step_feat, raw_step_dist = topo_out
            self.last_step_dist = raw_step_dist.detach()
            self.last_perms = perms.detach()
        else:
            perms, inv_perms, step_feat = topo_out
            self.last_step_dist = None
            self.last_perms = None

        if self.zero_step_feat:
            step_feat = torch.zeros_like(step_feat)
            step_feat[:, :, :, 0] = mask_t.unsqueeze(1).to(step_feat.dtype)

        # 2. Upstream Sequence + Local Motif Stem
        if self.track in ("bi", "seq") and esm is not None and self.seq_stem is not None:
            hs = self.seq_stem(torch.cat([esm.masked_fill(~valid, 0.0), phys], dim=-1)).masked_fill(~valid, 0.0)
            if self.local_motif_cnn is not None:
                hs = self.local_motif_cnn(hs, mask_t, drop_path_prob=self.branch_drop)
        else:
            hs = None

        # 3. Residue-aligned Cross-Modal Fusion
        if self.track == "bi":
            assert hs is not None and hg is not None and self.modal_norm is not None
            if self.modal_fusion is not None and self.modal_proj is not None:
                u_m, v_m = self.modal_fusion(torch.cat([hs, hg], dim=-1)).chunk(2, dim=-1)
                h = self.modal_norm(hs + hg + self.modal_proj(F.silu(u_m) * v_m)).masked_fill(~valid, 0.0)
            else:
                h = self.modal_norm(hs + hg).masked_fill(~valid, 0.0)
        elif self.track == "seq":
            assert hs is not None
            h = hs
        else:
            assert hg is not None
            h = hg

        shortcut_h: Optional[torch.Tensor] = None
        if self.parallel_shortcut is not None:
            sc = self.parallel_shortcut(h.transpose(1, 2)).transpose(1, 2)
            shortcut_h = sc.masked_fill(~valid, 0.0)

        # 4. State-space layers
        delta_layers = []
        opp_layers = []
        norm_layers = []
        for block in self.blocks:
            h = block(
                h,
                mask_t,
                perms,
                inv_perms,
                step_feat,
                geo_cond=hg,
                v_side=v_side,
                record_diagnostics=record_diagnostics,
            )
            if record_diagnostics and block.mixer is not None:
                if block.mixer.last_delta_head is not None:
                    delta_layers.append(block.mixer.last_delta_head)
                if block.mixer.last_dipole_opp_head is not None:
                    opp_layers.append(block.mixer.last_dipole_opp_head)
                if block.mixer.last_dipole_norm_head is not None:
                    norm_layers.append(block.mixer.last_dipole_norm_head)

        if record_diagnostics:
            self.last_delta_mean = torch.stack(delta_layers, dim=0).mean(dim=0) if delta_layers else None
            self.last_dipole_opp = torch.stack(opp_layers, dim=0).mean(dim=0) if opp_layers else None
            self.last_dipole_norm = torch.stack(norm_layers, dim=0).mean(dim=0) if norm_layers else None
        else:
            self.last_delta_mean = None
            self.last_dipole_opp = None
            self.last_dipole_norm = None

        if shortcut_h is not None:
            h = h + shortcut_h

        h = self.final_norm(h).masked_fill(~valid, 0.0)

        if self.readout is not None:
            z_pep, importance = self.readout(h, mask_t)
            self.last_residue_importance = importance.detach()
        else:
            m_f = valid.to(h.dtype)
            z_pep = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
            self.last_residue_importance = None

        return self.classifier(z_pep).squeeze(-1)


TopoMamba = TopoPeptiMamba3D


# Competing baseline architectures

def _peptitox_rbf(D: torch.Tensor, d_min: float = 0.0, d_max: float = 20.0, d_count: int = 16) -> torch.Tensor:
    mu = torch.linspace(d_min, d_max, d_count, device=D.device, dtype=D.dtype)
    sigma = (d_max - d_min) / d_count
    return torch.exp(-((D.unsqueeze(-1) - mu) / sigma) ** 2)


def _peptitox_quaternions(R: torch.Tensor) -> torch.Tensor:
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    Rxx, Ryy, Rzz = diag.unbind(-1)
    magnitudes = 0.5 * torch.sqrt(
        torch.abs(
            1.0
            + torch.stack(
                [Rxx - Ryy - Rzz, -Rxx + Ryy - Rzz, -Rxx - Ryy + Rzz],
                dim=-1,
            )
        )
        + 1e-8
    )
    signs = torch.sign(
        torch.stack(
            [R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]],
            dim=-1,
        )
    )
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    xyz = signs * magnitudes
    w = 0.5 * torch.sqrt(F.relu(1.0 + diag.sum(-1, keepdim=True)) + 1e-8)
    return safe_normalize(torch.cat([xyz, w], dim=-1), dim=-1)


def _peptitox_node_angles_single(X_pep: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    L = X_pep.size(0)
    if L < 2:
        return X_pep.new_zeros(L, 12)
    coords = X_pep[:, :3].reshape(3 * L, 3)
    dX = coords[1:] - coords[:-1]
    U = safe_normalize(dX, dim=-1, eps=eps)
    u_2, u_1, u_0 = U[:-2], U[1:-1], U[2:]
    n_2 = safe_normalize(torch.linalg.cross(u_2, u_1, dim=-1), dim=-1, eps=eps)
    n_1 = safe_normalize(torch.linalg.cross(u_1, u_0, dim=-1), dim=-1, eps=eps)

    cosD = (n_2 * n_1).sum(-1).clamp(-1.0 + eps, 1.0 - eps)
    s = torch.sign((u_2 * n_1).sum(-1))
    s = torch.where(s == 0, torch.ones_like(s), s)
    D = F.pad(s * torch.acos(cosD), (1, 2)).reshape(L, 3)
    dihedral = torch.cat([torch.cos(D), torch.sin(D)], dim=1)

    cosB = (u_2 * u_1).sum(-1).clamp(-1.0 + eps, 1.0 - eps)
    B_ang = F.pad(torch.acos(cosB), (1, 2)).reshape(L, 3)
    bond_angles = torch.cat([torch.cos(B_ang), torch.sin(B_ang)], dim=1)
    return torch.cat([dihedral, bond_angles], dim=1)


def _build_peptitox_graph_features(
    X_batch: torch.Tensor,
    esm_batch: torch.Tensor,
    mask: torch.Tensor,
    radius: float = 15.0,
    augment_eps: float = 0.0,
    training: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pure-PyTorch batched builder matching `PeptiTox.py` + `ProteinGraphDataset.py` (`r=15.0, loop=True`):
      - Flattens valid nodes across the batch into `h_V [N_valid, 1464]` (`1280 ESM2 + 184 geo_node`)
      - Builds within-peptide `< 15 A` C_alpha edges `edge_index [2, E_valid]` and `h_E [E_valid, 450]`
    """
    B = X_batch.size(0)
    lengths = mask.sum(dim=1)
    x_list = []
    esm_list = []
    ang_list = []
    src_list = []
    dst_list = []
    seq_off_list = []
    batch_id_list = []

    node_offset = 0
    for b in range(B):
        Lb = int(lengths[b].item())
        Xb = X_batch[b, :Lb]
        hb = esm_batch[b, :Lb]
        if training and augment_eps > 0.0:
            Xb = Xb + augment_eps * torch.randn_like(Xb)
            hb = hb + augment_eps * torch.randn_like(hb)
        x_list.append(Xb)
        esm_list.append(hb)
        ang_list.append(_peptitox_node_angles_single(Xb))

        ca = Xb[:, 1]
        dist_ca = safe_norm(ca.unsqueeze(1) - ca.unsqueeze(0), dim=-1)
        src_local, dst_local = torch.nonzero(dist_ca < radius, as_tuple=True)
        src_list.append(src_local + node_offset)
        dst_list.append(dst_local + node_offset)
        seq_off_list.append((src_local - dst_local).float())
        batch_id_list.append(torch.full((Lb,), b, device=X_batch.device, dtype=torch.long))
        node_offset += Lb

    X = torch.cat(x_list, dim=0)            # [N_v, 5, 3]
    h_esm = torch.cat(esm_list, dim=0)      # [N_v, 1280]
    node_angles = torch.cat(ang_list, dim=0)  # [N_v, 12]
    src_idx = torch.cat(src_list, dim=0)
    dst_idx = torch.cat(dst_list, dim=0)
    edge_index = torch.stack([src_idx, dst_idx], dim=0)
    seq_d = torch.cat(seq_off_list, dim=0)
    batch_id = torch.cat(batch_id_list, dim=0)

    # 16-D edge positional embeddings
    freq = torch.exp(
        torch.arange(0, 16, 2, dtype=X.dtype, device=X.device) * -(math.log(10000.0) / 16.0)
    )
    pe_ang = seq_d.unsqueeze(-1) * freq
    pos_emb = torch.cat([torch.cos(pe_ang), torch.sin(pe_ang)], dim=-1)  # [E, 16]

    # 160-D node distances & 400-D edge distances (RBF over [0, 20 A], 16 bins)
    intra_pairs = [(1, 0), (1, 2), (1, 3), (0, 2), (0, 3), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3)]
    node_dist = torch.cat(
        [_peptitox_rbf(safe_norm(X[:, a] - X[:, b], dim=-1)) for a, b in intra_pairs],
        dim=-1,
    )  # [N_v, 160]

    X_src = X[src_idx]  # [E, 5, 3]
    X_dst = X[dst_idx]  # [E, 5, 3]
    diff_25 = X_src.unsqueeze(2) - X_dst.unsqueeze(1)  # [E, 5, 5, 3]
    edge_dist = _peptitox_rbf(safe_norm(diff_25, dim=-1)).reshape(src_idx.size(0), 400)

    # Local frames, 12-D node directions, 30-D edge directions, 4-D quaternions
    X_N, X_Ca, X_C = X[:, 0], X[:, 1], X[:, 2]
    u = safe_normalize(X_Ca - X_N, dim=-1)
    v = safe_normalize(X_C - X_Ca, dim=-1)
    b_vec = safe_normalize(u - v, dim=-1)
    n_vec = safe_normalize(torch.linalg.cross(u, v, dim=-1), dim=-1)
    local_frame = torch.stack([b_vec, n_vec, torch.linalg.cross(b_vec, n_vec, dim=-1)], dim=-1)

    t_node = safe_normalize(X[:, [0, 2, 3, 4]] - X_Ca.unsqueeze(1), dim=-1)
    node_dir = torch.matmul(t_node, local_frame).reshape(X.size(0), 12)

    node_j, node_i = src_idx, dst_idx
    t_ji = safe_normalize(X[node_j] - X_Ca[node_i].unsqueeze(1), dim=-1)
    edge_dir_ji = torch.matmul(t_ji, local_frame[node_i]).reshape(src_idx.size(0), 15)
    t_ij = safe_normalize(X[node_i] - X_Ca[node_j].unsqueeze(1), dim=-1)
    edge_dir_ij = torch.matmul(t_ij, local_frame[node_j]).reshape(src_idx.size(0), 15)
    edge_dir = torch.cat([edge_dir_ji, edge_dir_ij], dim=-1)  # [E, 30]

    r_mat = torch.matmul(local_frame[node_i].transpose(-1, -2), local_frame[node_j])
    edge_quat = _peptitox_quaternions(r_mat)  # [E, 4]

    geo_node = torch.cat([node_angles, node_dist, node_dir], dim=-1)  # [N_v, 184]
    h_V = torch.cat([h_esm, geo_node], dim=-1)                        # [N_v, 1464]
    h_E = torch.cat([pos_emb, edge_quat, edge_dist, edge_dir], dim=-1)  # [E_v, 450]
    return h_V, edge_index, h_E, batch_id


def _safe_bn1d(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    if x.size(0) <= 1 and bn.training:
        return x
    return bn(x)


def _segment_mean(x: torch.Tensor, batch_id: torch.Tensor, num_segments: int) -> torch.Tensor:
    out = x.new_zeros((num_segments, x.size(-1)))
    out.index_add_(0, batch_id, x)
    counts = x.new_zeros((num_segments, 1))
    counts.index_add_(0, batch_id, x.new_ones((x.size(0), 1)))
    return out / counts.clamp(min=1.0)



TopoTox = TopoPeptiMamba3D

class _PureTransformerConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, heads: int = 4, dropout: float = 0.2, edge_dim: int = 128):
        super().__init__()
        self.heads = heads
        self.out_channels = out_channels
        self.dropout = dropout
        self.lin_query = nn.Linear(in_channels, heads * out_channels)
        self.lin_key = nn.Linear(in_channels, heads * out_channels)
        self.lin_value = nn.Linear(in_channels, heads * out_channels)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        H, C = self.heads, self.out_channels
        src, dst = edge_index[0], edge_index[1]

        q = self.lin_query(x).view(N, H, C)
        k = self.lin_key(x).view(N, H, C)
        v = self.lin_value(x).view(N, H, C)
        e = self.lin_edge(edge_attr).view(-1, H, C)

        k_e = k[src] + e
        v_e = v[src] + e
        scores = (q[dst] * k_e).sum(dim=-1) / math.sqrt(float(C))

        max_per_dst = scores.new_full((N, H), -1e9)
        max_per_dst.scatter_reduce_(
            0, dst.unsqueeze(-1).expand(-1, H), scores.detach(), reduce="amax", include_self=True
        )
        exp_scores = torch.exp(scores - max_per_dst[dst])
        denom = scores.new_zeros((N, H))
        denom.index_add_(0, dst, exp_scores)
        alpha = exp_scores / denom[dst].clamp(min=1e-12)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        out = x.new_zeros((N, H, C))
        out.index_add_(0, dst, alpha.unsqueeze(-1) * v_e)
        return out.reshape(N, H * C)


class _PeptiToxEdgeMLP(nn.Module):
    def __init__(self, num_hidden: int, dropout: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(num_hidden)
        self.W11 = nn.Linear(3 * num_hidden, num_hidden)
        self.W12 = nn.Linear(num_hidden, num_hidden)
        self.act = nn.GELU()

    def forward(self, h_V: torch.Tensor, edge_index: torch.Tensor, h_E: torch.Tensor) -> torch.Tensor:
        src_idx, dst_idx = edge_index[0], edge_index[1]
        h_EV = torch.cat([h_V[src_idx], h_E, h_V[dst_idx]], dim=-1)
        msg = self.W12(self.act(self.W11(h_EV)))
        return _safe_bn1d(self.norm, h_E + self.dropout(msg))


class _PeptiToxContext(nn.Module):
    def __init__(self, num_hidden: int):
        super().__init__()
        self.V_MLP_g = nn.Sequential(
            nn.Linear(num_hidden, num_hidden),
            nn.ReLU(),
            nn.Linear(num_hidden, num_hidden),
            nn.Sigmoid(),
        )

    def forward(self, h_V: torch.Tensor, batch_id: torch.Tensor, num_graphs: int) -> torch.Tensor:
        c_V = _segment_mean(h_V, batch_id, num_graphs)
        return h_V * self.V_MLP_g(c_V[batch_id])


class _PeptiToxGNNLayer(nn.Module):
    def __init__(self, num_hidden: int = 128, dropout: float = 0.2, num_heads: int = 4):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.LayerNorm(num_hidden), nn.LayerNorm(num_hidden)])
        self.attention = _PureTransformerConv(
            in_channels=num_hidden,
            out_channels=num_hidden // num_heads,
            heads=num_heads,
            dropout=dropout,
            edge_dim=num_hidden,
        )
        self.ffn = nn.Sequential(
            nn.Linear(num_hidden, num_hidden * 4),
            nn.ReLU(),
            nn.Linear(num_hidden * 4, num_hidden),
        )
        self.edge_update = _PeptiToxEdgeMLP(num_hidden, dropout)
        self.context = _PeptiToxContext(num_hidden)

    def forward(
        self, h_V: torch.Tensor, edge_index: torch.Tensor, h_E: torch.Tensor, batch_id: torch.Tensor, num_graphs: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dh = self.attention(h_V, edge_index, h_E)
        h_V = self.norm[0](h_V + self.dropout(dh))
        dh = self.ffn(h_V)
        h_V = self.norm[1](h_V + self.dropout(dh))
        h_E = self.edge_update(h_V, edge_index, h_E)
        h_V = self.context(h_V, batch_id, num_graphs)
        return h_V, h_E


class PeptiToxBaseline(nn.Module):
    """Batched PyTorch implementation of PeptiTox (Wang et al., JCIM 2025)."""

    def __init__(
        self,
        node_input_dim: int = 1280 + 184,
        edge_input_dim: int = 450,
        hidden_dim: int = 128,
        num_layers: int = 4,
        augment_eps: float = 0.10,
        dropout: float = 0.20,
        radius: float = 15.0,
    ):
        super().__init__()
        self.augment_eps = augment_eps
        self.radius = radius
        self.last_aux_loss: torch.Tensor | float = 0.0

        self.node_embedding = nn.Linear(node_input_dim, hidden_dim)
        self.edge_embedding = nn.Linear(edge_input_dim, hidden_dim)
        self.norm_nodes = nn.BatchNorm1d(hidden_dim)
        self.norm_edges = nn.BatchNorm1d(hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_e = nn.Linear(hidden_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [_PeptiToxGNNLayer(num_hidden=hidden_dim, dropout=dropout, num_heads=4) for _ in range(num_layers)]
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        X = batch["coords_5atom"]
        esm = batch["esm_emb"]
        mask = batch["mask"]
        B = X.size(0)
        h_V, edge_index, h_E, batch_id = _build_peptitox_graph_features(
            X, esm, mask, radius=self.radius, augment_eps=self.augment_eps, training=self.training
        )
        h_V = self.W_v(_safe_bn1d(self.norm_nodes, self.node_embedding(h_V)))
        h_E = self.W_e(_safe_bn1d(self.norm_edges, self.edge_embedding(h_E)))
        for layer in self.layers:
            h_V, h_E = layer(h_V, edge_index, h_E, batch_id, B)
        graph_emb = _segment_mean(h_V, batch_id, B)
        return self.classifier(graph_emb).squeeze(-1)


def _build_masked_radius_adj(coords_5atom: torch.Tensor, mask: torch.Tensor, radius: float = 15.0) -> torch.Tensor:
    ca = coords_5atom[:, :, 1, :]
    dist = safe_norm(ca.unsqueeze(2) - ca.unsqueeze(1), dim=-1)
    pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1)
    return ((dist < radius) & pair_valid).to(coords_5atom.dtype)


def _masked_mean_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m_f = mask.unsqueeze(-1).to(h.dtype)
    return (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)


class GCNBaseline(nn.Module):
    """3-layer 15A C_alpha GCN baseline (Kipf & Welling, 2017; ESM-2 node features)."""

    def __init__(self, esm_dim: int = 1280, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.20):
        super().__init__()
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.in_proj = nn.Sequential(nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        X, esm, mask = batch["coords_5atom"], batch["esm_emb"], batch["mask"]
        adj = _build_masked_radius_adj(X, mask, radius=15.0)
        deg_inv_sqrt = adj.sum(dim=-1).clamp(min=1.0).pow(-0.5)
        norm_adj = deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(-2)

        h = self.in_proj(esm).masked_fill(~mask.unsqueeze(-1), 0.0)
        for lin, norm in zip(self.lins, self.norms):
            h = self.drop(F.relu(norm(lin(torch.bmm(norm_adj, h))))).masked_fill(~mask.unsqueeze(-1), 0.0)
        return self.classifier(_masked_mean_pool(h, mask)).squeeze(-1)


class ChebConvBaseline(nn.Module):
    """3-layer Chebyshev spectral GNN baseline (K=3; Defferrard et al., 2016; ESM-2 node features)."""

    def __init__(self, esm_dim: int = 1280, hidden_dim: int = 128, num_layers: int = 3, K: int = 3, dropout: float = 0.20):
        super().__init__()
        self.K = K
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.in_proj = nn.Sequential(nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.cheb_lins = nn.ModuleList([nn.Linear(K * hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        X, esm, mask = batch["coords_5atom"], batch["esm_emb"], batch["mask"]
        adj = _build_masked_radius_adj(X, mask, radius=15.0)
        eye = torch.eye(adj.size(1), device=adj.device, dtype=adj.dtype).unsqueeze(0)
        adj_noloop = adj * (1.0 - eye)
        deg_inv_sqrt = adj_noloop.sum(dim=-1).clamp(min=1.0).pow(-0.5)
        L_tilde = -(deg_inv_sqrt.unsqueeze(-1) * adj_noloop * deg_inv_sqrt.unsqueeze(-2))

        h = self.in_proj(esm).masked_fill(~mask.unsqueeze(-1), 0.0)
        for lin, norm in zip(self.cheb_lins, self.norms):
            Tx_0 = h
            outs = [Tx_0]
            if self.K > 1:
                Tx_1 = torch.bmm(L_tilde, h)
                outs.append(Tx_1)
                for _ in range(2, self.K):
                    Tx_2 = 2.0 * torch.bmm(L_tilde, Tx_1) - Tx_0
                    outs.append(Tx_2)
                    Tx_0, Tx_1 = Tx_1, Tx_2
            h = self.drop(F.relu(norm(lin(torch.cat(outs, dim=-1))))).masked_fill(~mask.unsqueeze(-1), 0.0)
        return self.classifier(_masked_mean_pool(h, mask)).squeeze(-1)


class GraphSAGEBaseline(nn.Module):
    """3-layer mean-aggregation GraphSAGE baseline (Hamilton et al., 2017; ESM-2 node features)."""

    def __init__(self, esm_dim: int = 1280, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.20):
        super().__init__()
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.in_proj = nn.Sequential(nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.lin_neigh = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_layers)])
        self.lin_root = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        X, esm, mask = batch["coords_5atom"], batch["esm_emb"], batch["mask"]
        adj = _build_masked_radius_adj(X, mask, radius=15.0)
        mean_adj = adj / adj.sum(dim=-1, keepdim=True).clamp(min=1.0)

        h = self.in_proj(esm).masked_fill(~mask.unsqueeze(-1), 0.0)
        for l_n, l_r, norm in zip(self.lin_neigh, self.lin_root, self.norms):
            h = self.drop(F.relu(norm(l_n(torch.bmm(mean_adj, h)) + l_r(h)))).masked_fill(~mask.unsqueeze(-1), 0.0)
        return self.classifier(_masked_mean_pool(h, mask)).squeeze(-1)


class _CanonicalGATLayer(nn.Module):
    def __init__(self, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.lin = nn.Linear(hidden_dim, heads * self.head_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, 1, heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, 1, heads, self.head_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = h.shape
        wh = self.lin(h).view(B, L, self.heads, self.head_dim)
        e_src = (wh * self.att_src).sum(dim=-1)
        e_dst = (wh * self.att_dst).sum(dim=-1)
        scores = F.leaky_relu(e_dst.unsqueeze(2) + e_src.unsqueeze(1), negative_slope=0.2)
        scores = scores.masked_fill(adj_mask.unsqueeze(-1) <= 0.0, -1e9)
        attn = self.drop(torch.softmax(scores, dim=2))
        agg = torch.einsum("bijh,bjhd->bihd", attn, wh).reshape(B, L, -1)
        return self.drop(F.elu(self.norm(agg))).masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class GATBaseline(nn.Module):
    """3-layer 4-head 15A C_alpha GAT baseline (Velickovic et al., 2018; ESM-2 node features)."""

    def __init__(self, esm_dim: int = 1280, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.20):
        super().__init__()
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.in_proj = nn.Sequential(nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU())
        self.layers = nn.ModuleList([_CanonicalGATLayer(hidden_dim, heads=4, dropout=dropout) for _ in range(num_layers)])
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        X, esm, mask = batch["coords_5atom"], batch["esm_emb"], batch["mask"]
        adj = _build_masked_radius_adj(X, mask, radius=15.0)
        h = self.in_proj(esm).masked_fill(~mask.unsqueeze(-1), 0.0)
        for layer in self.layers:
            h = layer(h, adj, mask)
        return self.classifier(_masked_mean_pool(h, mask)).squeeze(-1)


class ToxIBTLBaseline(nn.Module):
    """
    `ToxIBTL` (Wei et al., Bioinformatics 2022):
    Evolutionary BLOSUM62 + AAindex BiGRU fused with 420-D FEGS composition via
    variational information bottleneck compression (`beta_kl = 1e-3`, without ESM-2).
    """

    def __init__(self, hidden_dim: int = 128, ib_dim: int = 128, beta_kl: float = 1e-3, dropout: float = 0.20):
        super().__init__()
        self.beta_kl = beta_kl
        self.last_aux_loss: torch.Tensor | float = 0.0

        self.seq_proj = nn.Sequential(
            nn.Linear(40, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.fegs_mlp = nn.Sequential(
            nn.Linear(420, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, hidden_dim),
            nn.GELU(),
        )
        fused_dim = 3 * hidden_dim
        self.fc_mu = nn.Linear(fused_dim, ib_dim)
        self.fc_logvar = nn.Linear(fused_dim, ib_dim)
        self.classifier = nn.Sequential(
            nn.Linear(ib_dim, ib_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ib_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch["mask"]
        evo = torch.cat([batch["blosum62"], batch["aaindex_summary"]], dim=-1)
        x_seq = self.seq_proj(evo).masked_fill(~mask.unsqueeze(-1), 0.0)
        gru_out, _ = self.bigru(x_seq)
        seq_pool = _masked_mean_pool(gru_out, mask)
        fegs_emb = self.fegs_mlp(batch["fegs_global"])

        h = torch.cat([seq_pool, fegs_emb], dim=-1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10.0, 4.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
            self.last_aux_loss = self.beta_kl * kl
        else:
            z = mu
            self.last_aux_loss = 0.0
        return self.classifier(z).squeeze(-1)


class CAPTPBaseline(nn.Module):
    """CAPTP baseline (Jiao et al., Bioinformatics 2024): residue embeddings, multi-scale 1D conv, and 2-layer Transformer."""

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.20):
        super().__init__()
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.aa_emb = nn.Embedding(21, hidden_dim, padding_idx=0)
        b_dim = hidden_dim // 3
        self.conv3 = nn.Conv1d(hidden_dim, b_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(hidden_dim, b_dim, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(hidden_dim, hidden_dim - 2 * b_dim, kernel_size=7, padding=3)
        self.conv_norm = nn.LayerNorm(hidden_dim)

        pe = torch.zeros(MAX_SEQ_LEN, hidden_dim)
        pos = torch.arange(0, MAX_SEQ_LEN, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, hidden_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_enc", pe.unsqueeze(0), persistent=False)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch["mask"]
        L = mask.size(1)
        x = self.aa_emb(batch["aa_ids"].clamp(0, 20)).masked_fill(~mask.unsqueeze(-1), 0.0)
        xt = x.transpose(1, 2)
        c = torch.cat([F.relu(self.conv3(xt)), F.relu(self.conv5(xt)), F.relu(self.conv7(xt))], dim=1).transpose(1, 2)
        h = self.conv_norm(x + c + self.pos_enc[:, :L]).masked_fill(~mask.unsqueeze(-1), 0.0)
        h = self.encoder(h, src_key_padding_mask=~mask).masked_fill(~mask.unsqueeze(-1), 0.0)
        return self.classifier(_masked_mean_pool(h, mask)).squeeze(-1)


class ToxMSRCBaseline(nn.Module):
    """ToxMSRC baseline (Zhang et al., Bioinformatics 2025): overlapping dipeptide embeddings, multi-scale 1D CNN, and residual BiLSTM."""

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.20):
        super().__init__()
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.dipep_emb = nn.Embedding(401, hidden_dim, padding_idx=0)
        b_dim = hidden_dim // 3
        self.conv3 = nn.Conv1d(hidden_dim, b_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(hidden_dim, b_dim, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(hidden_dim, hidden_dim - 2 * b_dim, kernel_size=7, padding=3)
        self.conv_norm = nn.LayerNorm(hidden_dim)
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.res_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        aa = batch["aa_ids"].long().clamp(0, 20)
        mask = batch["mask"]
        if aa.size(1) > 1:
            a1 = aa[:, :-1]
            a2 = aa[:, 1:]
            d_mask = mask[:, :-1] & mask[:, 1:]
            dipep_ids = torch.where(d_mask, (a1 - 1).clamp(min=0) * 20 + (a2 - 1).clamp(min=0) + 1, torch.zeros_like(a1))
        else:
            d_mask = mask
            dipep_ids = aa

        x = self.dipep_emb(dipep_ids).masked_fill(~d_mask.unsqueeze(-1), 0.0)
        xt = x.transpose(1, 2)
        ms = torch.cat([F.relu(self.conv3(xt)), F.relu(self.conv5(xt)), F.relu(self.conv7(xt))], dim=1).transpose(1, 2)
        h_cnn = self.conv_norm(x + self.drop(ms)).masked_fill(~d_mask.unsqueeze(-1), 0.0)
        h_lstm, _ = self.bilstm(h_cnn)
        h = self.res_norm(h_cnn + self.drop(h_lstm)).masked_fill(~d_mask.unsqueeze(-1), 0.0)
        return self.classifier(_masked_mean_pool(h, d_mask)).squeeze(-1)


class _IsotropicEGNNLayer(nn.Module):
    """Reflection-symmetric C_alpha-only E(n)-EGNN layer (Satorras et al. 2021 / StrucToxNet)."""

    def __init__(self, hidden_dim: int = 192, dropout: float = 0.15):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )
        nn.init.xavier_uniform_(self.coord_mlp[-1].weight, gain=0.01)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, h: torch.Tensor, x_ca: torch.Tensor, adj_noloop: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = h.shape
        diff = x_ca.unsqueeze(2) - x_ca.unsqueeze(1)
        dist_sq = (diff.square().sum(dim=-1, keepdim=True) / 25.0).clamp(max=16.0)
        hi = h.unsqueeze(2).expand(B, L, L, D)
        hj = h.unsqueeze(1).expand(B, L, L, D)
        m_ij = self.edge_mlp(torch.cat([hi, hj, dist_sq], dim=-1)) * adj_noloop.unsqueeze(-1)

        coord_w = torch.tanh(self.coord_mlp(m_ij)) * adj_noloop.unsqueeze(-1)
        deg = adj_noloop.sum(dim=2, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        dx = (diff / (safe_norm(diff, dim=-1, keepdim=True) + 1.0) * coord_w).sum(dim=2) / deg.squeeze(2)
        x_new = (x_ca + dx) * mask.unsqueeze(-1).to(x_ca.dtype)

        m_i = m_ij.sum(dim=2) / adj_noloop.sum(dim=2, keepdim=True).clamp(min=1.0)
        h_new = self.norm(h + self.node_mlp(torch.cat([h, m_i], dim=-1))).masked_fill(~mask.unsqueeze(-1), 0.0)
        return h_new, x_new


class StrucToxNetBaseline(nn.Module):
    """
    StrucToxNet baseline (Jiao et al., BMC Biology 2025):
    Min-max normalized PLM embeddings + isotropic C_alpha-only E(n)-EGNN + BiLSTM sequence-structure fusion.
    """

    def __init__(self, esm_dim: int = 1280, hidden_dim: int = 192, num_layers: int = 3, dropout: float = 0.20):
        super().__init__()
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.in_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.egnn_layers = nn.ModuleList([_IsotropicEGNNLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        X, esm, mask = batch["coords_5atom"], batch["esm_emb"], batch["mask"]
        valid = mask.unsqueeze(-1)
        e_min = esm.masked_fill(~valid, 1e9).amin(dim=(1, 2), keepdim=True)
        e_max = esm.masked_fill(~valid, -1e9).amax(dim=(1, 2), keepdim=True)
        esm_norm = ((esm - e_min) / (e_max - e_min).clamp(min=1e-6)).masked_fill(~valid, 0.0)

        h0 = self.in_proj(esm_norm).masked_fill(~valid, 0.0)
        Xc = center_valid_coordinates(X, mask)
        x_ca = Xc[:, :, 1, :]
        adj = _build_masked_radius_adj(Xc, mask, radius=15.0)
        eye = torch.eye(adj.size(1), device=adj.device, dtype=adj.dtype).unsqueeze(0)
        adj_noloop = adj * (1.0 - eye)

        h_struct = h0
        for layer in self.egnn_layers:
            h_struct, x_ca = layer(h_struct, x_ca, adj_noloop, mask)

        h_seq, _ = self.bilstm(h0)
        h_seq = h_seq.masked_fill(~valid, 0.0)
        z = torch.cat([_masked_mean_pool(h_struct, mask), _masked_mean_pool(h_seq, mask)], dim=-1)
        return self.classifier(z).squeeze(-1)


class _PositionSpecificMultiScaleCNN(nn.Module):
    """Fixed-length (L=50) parallel `PSConv` (k in {3, 5, 7}) + sigmoid-softmax scale attention (`ToxMamba`)."""

    def __init__(self, d_model: int, fixed_len: int = MAX_SEQ_LEN):
        super().__init__()
        self.fixed_len = fixed_len
        self.convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.pos_mix = nn.ModuleList([nn.Linear(fixed_len, fixed_len) for _ in range(3)])
        self.scale_gate = nn.Linear(d_model, 3)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_pad: torch.Tensor, mask_pad: torch.Tensor) -> torch.Tensor:
        xt = x_pad.transpose(1, 2)
        scales = [F.silu(pmix(conv(xt))).transpose(1, 2) for conv, pmix in zip(self.convs, self.pos_mix)]
        stacked = torch.stack(scales, dim=2)
        w = torch.softmax(torch.sigmoid(self.scale_gate(x_pad)), dim=-1).unsqueeze(-1)
        fused = (stacked * w).sum(dim=2)
        return self.norm(x_pad + fused).masked_fill(~mask_pad.unsqueeze(-1), 0.0)


class ToxMambaBaseline(nn.Module):
    """ToxMamba baseline (Fang et al., Briefings in Bioinformatics 2026): fixed-length multi-scale CNN and 1D selective SSM."""

    def __init__(self, esm_dim: int = 1280, hidden_dim: int = 192, num_layers: int = 2, dropout: float = 0.20):
        super().__init__()
        self.last_aux_loss: torch.Tensor | float = 0.0
        self.stem = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ps_cnn = _PositionSpecificMultiScaleCNN(hidden_dim, fixed_len=MAX_SEQ_LEN)
        self.ssm_layers = nn.ModuleList(
            [
                TopoMambaBlock(
                    d_model=hidden_dim,
                    d_state=16,
                    d_conv=3,
                    expand=2,
                    dropout=dropout,
                    use_mamba=True,
                    use_geo_dt=False,
                    use_dipole_scan=False,
                        dt_init_range=(0.001, 0.1),
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def get_last_linear(self) -> nn.Linear:
        return self.classifier[-1]  # type: ignore[return-value]

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        esm = batch["esm_emb"]
        mask = batch["mask"]
        L = esm.size(1)
        if L < MAX_SEQ_LEN:
            esm_50 = F.pad(esm, (0, 0, 0, MAX_SEQ_LEN - L), value=0.0)
            mask_50 = F.pad(mask, (0, MAX_SEQ_LEN - L), value=False)
        else:
            esm_50 = esm[:, :MAX_SEQ_LEN]
            mask_50 = mask[:, :MAX_SEQ_LEN]

        h0 = self.stem(esm_50).masked_fill(~mask_50.unsqueeze(-1), 0.0)
        h_ps = self.ps_cnn(h0, mask_50)
        perms, inv_perms, step_feat = build_3d_topologies(None, mask_50, scan_topology="bi_1d")
        h = h_ps
        for blk in self.ssm_layers:
            h = blk(h, mask_50, perms, inv_perms, step_feat)
        h_out = self.norm(h + h_ps).masked_fill(~mask_50.unsqueeze(-1), 0.0)
        return self.classifier(_masked_mean_pool(h_out, mask_50)).squeeze(-1)


# Model and ablation factory

ABLATION_CONFIGS: Dict[str, Dict[str, Any]] = {
    "full_model": {},
    "wo_module1": {
        "use_cnn": False,
        "no_frame_angles": True,
        "use_physico_stem": False,
        "use_modal_gate": False,
        "use_parallel_shortcut": True,
    },
    "wo_module2": {
        "scan_topology": "bi_1d",
        "active_head_mask": (1, 1, 0, 0),
        "zero_step_feat": True,
        "use_geo_dt": False,
    },
    "wo_module3": {
        "dt_init_range": (0.001, 0.1),
        "use_geo_dt": False,
        "use_dipole_scan": False,
        "pooling": "mean",
        "no_frame_angles": True,
    },
    "abl_bi1d_only": {
        "scan_topology": "bi_1d",
        "active_head_mask": (1, 1, 0, 0),
        "zero_step_feat": True,
        "use_geo_dt": False,
        "use_dipole_scan": False,
    },
    "abl_spatial3d_only": {
        "scan_topology": "spatial_3d_only",
        "active_head_mask": (0, 0, 1, 1),
        "use_cnn": False,
        "skip_cov_conv1d": True,
        "use_physico_stem": False,
        "use_modal_gate": False,
    },
    "abl_no_dipole_scan": {
        "use_dipole_scan": False,
    },
    "abl_no_horizon_geodt": {
        "dt_init_range": (0.001, 0.1),
        "use_geo_dt": False,
    },
    "abl_no_local_cnn": {
        "use_cnn": False,
        "skip_cov_conv1d": True,
        "use_physico_stem": False,
    },
    "abl_seq_only": {
        "track": "seq",
    },
    "abl_geo_only": {
        "track": "geo",
    },
    "abl_no_mamba": {
        "use_mamba": False,
    },
}

ABLATION_ALIASES: Dict[str, str] = {
    "full_model": "full_model",
    "wo_local_stems": "wo_module1",
    "wo_4way_3d_traj": "wo_module2",
    "wo_calib_and_dipole": "wo_module3",
    "covalent_2way_only": "abl_bi1d_only",
    "surface_2way_only": "abl_spatial3d_only",
    "wo_dipole_scan": "abl_no_dipole_scan",
    "wo_horizon_calib": "abl_no_horizon_geodt",
    "wo_local_cnn": "abl_no_local_cnn",
    "wo_structure": "abl_seq_only",
    "wo_esm2": "abl_geo_only",
    "wo_mamba_mixer": "abl_no_mamba",
}

BASELINE_REGISTRY: Dict[str, Any] = {
    "PeptiTox": PeptiToxBaseline,
    "GCN": GCNBaseline,
    "ChebConv": ChebConvBaseline,
    "GraphSAGE": GraphSAGEBaseline,
    "GAT": GATBaseline,
    "ToxIBTL": ToxIBTLBaseline,
    "CAPTP": CAPTPBaseline,
    "ToxMSRC": ToxMSRCBaseline,
    "StrucToxNet": StrucToxNetBaseline,
    "ToxMamba": ToxMambaBaseline,
}


def resolve_ablation_name(ablation_name: Optional[str]) -> str:
    if not ablation_name:
        return "full_model"
    canonical = ABLATION_ALIASES.get(ablation_name, ablation_name)
    if canonical not in ABLATION_CONFIGS:
        raise KeyError(f"Unknown ablation_name '{ablation_name}'. Valid: {list(ABLATION_CONFIGS.keys())}")
    return canonical


def is_proposed_family(model_name: str, ablation_name: Optional[str] = None) -> bool:
    if model_name in ("TopoTox", "TopoMamba", "TopoPeptiMamba3D", "full_model"):
        return True
    if model_name in ABLATION_CONFIGS or model_name in ABLATION_ALIASES:
        return True
    if ablation_name is not None and ablation_name not in ("", "none"):
        return True
    return False


def build_model(
    model_name: str = "TopoTox",
    ablation_name: Optional[str] = None,
    **kwargs: Any,
) -> nn.Module:
    """Instantiate TopoTox (or an ablation variant) or one of the baseline models."""
    if model_name in BASELINE_REGISTRY and not ablation_name:
        cls = BASELINE_REGISTRY[model_name]
        return cls(**kwargs)

    if model_name in ABLATION_CONFIGS or model_name in ABLATION_ALIASES:
        eff_abl = resolve_ablation_name(model_name)
    else:
        eff_abl = resolve_ablation_name(ablation_name)

    if model_name not in ("TopoTox", "TopoMamba", "TopoPeptiMamba3D", "full_model") and model_name not in ABLATION_CONFIGS and model_name not in ABLATION_ALIASES:
        raise KeyError(
            f"Unknown model_name '{model_name}'. Valid proposed/baselines: "
            f"{['TopoMamba', 'TopoPeptiMamba3D'] + list(BASELINE_REGISTRY.keys())}"
        )

    cfg = dict(ABLATION_CONFIGS[eff_abl])
    cfg.update(kwargs)
    return TopoPeptiMamba3D(**cfg)

