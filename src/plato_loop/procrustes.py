"""Closed-form Orthogonal Procrustes alignment + PCA compression + alignment loss.

Implements the geometric alignment map from Plato's Key:
    h_hat_R = s * (h_D - mu_D) @ R + mu_R
where R is obtained via thin SVD of the centered cross-covariance matrix
M = X_tilde^T @ Y_tilde, with optional rank-k PCA subspace compression.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


ScaleMode = Literal["norm_match", "least_squares"]


@dataclass
class ProcrustesMap:
    """Closed-form orthogonal Procrustes + global scale map from donor to recipient space."""

    mu_donor: np.ndarray          # (d_donor,)
    mu_recipient: np.ndarray      # (d_recipient,)
    rotation: np.ndarray          # (d_donor, d_recipient)
    scale: float
    scale_mode: ScaleMode = "norm_match"
    pca_dim: Optional[int] = None
    donor_pca: Optional[np.ndarray] = None
    recipient_pca: Optional[np.ndarray] = None
    subspace_rotation: Optional[np.ndarray] = None
    fit_stats: Optional[dict] = None

    @property
    def donor_dim(self) -> int:
        return int(self.mu_donor.shape[0])

    @property
    def recipient_dim(self) -> int:
        return int(self.mu_recipient.shape[0])

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Map donor hidden states (..., d_donor) -> recipient space (..., d_recipient)."""
        x_f64 = np.asarray(x, dtype=np.float64)
        centered = x_f64 - self.mu_donor
        mapped = self.scale * (centered @ self.rotation) + self.mu_recipient
        return mapped.astype(x.dtype if np.issubdtype(np.asarray(x).dtype, np.floating) else np.float32)

    def encode_donor_pca(self, x: np.ndarray) -> np.ndarray:
        """Project donor states into compact k-dim PCA coordinates for offline caching."""
        if self.donor_pca is None:
            raise ValueError("ProcrustesMap was fitted without pca_dim; donor_pca is None.")
        centered = np.asarray(x, dtype=np.float64) - self.mu_donor
        return (centered @ self.donor_pca).astype(np.float32)

    def decode_donor_pca_to_recipient(self, z_donor: np.ndarray) -> np.ndarray:
        """Map cached k-dim donor PCA coordinates directly into recipient hidden space."""
        if self.subspace_rotation is None or self.recipient_pca is None:
            raise ValueError("ProcrustesMap was fitted without pca_dim.")
        z_f64 = np.asarray(z_donor, dtype=np.float64)
        proj = self.subspace_rotation @ self.recipient_pca.T
        mapped = self.scale * (z_f64 @ proj) + self.mu_recipient
        return mapped.astype(np.float32)

    def save(self, path: str | Path) -> None:
        """Persist map arrays (.npz) and metadata (.json)."""
        base = Path(path)
        base.parent.mkdir(parents=True, exist_ok=True)
        npz_path = base.with_suffix(".npz")
        json_path = base.with_suffix(".json")

        arrays = {
            "mu_donor": self.mu_donor.astype(np.float32),
            "mu_recipient": self.mu_recipient.astype(np.float32),
            "rotation": self.rotation.astype(np.float32),
        }
        if self.donor_pca is not None:
            arrays["donor_pca"] = self.donor_pca.astype(np.float32)
        if self.recipient_pca is not None:
            arrays["recipient_pca"] = self.recipient_pca.astype(np.float32)
        if self.subspace_rotation is not None:
            arrays["subspace_rotation"] = self.subspace_rotation.astype(np.float32)

        np.savez_compressed(npz_path, **arrays)
        meta = {
            "donor_dim": self.donor_dim,
            "recipient_dim": self.recipient_dim,
            "scale": float(self.scale),
            "scale_mode": self.scale_mode,
            "pca_dim": self.pca_dim,
            "fit_stats": self.fit_stats or {},
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ProcrustesMap":
        """Load map arrays (.npz) and metadata (.json)."""
        base = Path(path)
        npz = np.load(base.with_suffix(".npz"))
        meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(
            mu_donor=npz["mu_donor"].astype(np.float64),
            mu_recipient=npz["mu_recipient"].astype(np.float64),
            rotation=npz["rotation"].astype(np.float64),
            scale=float(meta["scale"]),
            scale_mode=meta.get("scale_mode", "norm_match"),
            pca_dim=meta.get("pca_dim"),
            donor_pca=npz["donor_pca"].astype(np.float64) if "donor_pca" in npz else None,
            recipient_pca=npz["recipient_pca"].astype(np.float64) if "recipient_pca" in npz else None,
            subspace_rotation=(
                npz["subspace_rotation"].astype(np.float64) if "subspace_rotation" in npz else None
            ),
            fit_stats=meta.get("fit_stats"),
        )


def _compute_scale(
    x_rotated: np.ndarray,
    y_centered: np.ndarray,
    singular_values: np.ndarray,
    scale_mode: ScaleMode,
) -> tuple[float, float, float]:
    denom_norm = float(np.linalg.norm(x_rotated, ord="fro"))
    y_norm = float(np.linalg.norm(y_centered, ord="fro"))
    if denom_norm < 1e-12:
        return 1.0, 1.0, 1.0

    s_norm = y_norm / denom_norm
    s_ls = float(np.sum(singular_values)) / (denom_norm ** 2)
    chosen = s_norm if scale_mode == "norm_match" else s_ls
    return chosen, s_norm, s_ls


def fit_procrustes(
    x_donor: np.ndarray,
    y_recipient: np.ndarray,
    *,
    pca_dim: Optional[int] = None,
    scale_mode: ScaleMode = "norm_match",
) -> ProcrustesMap:
    """Fit closed-form Orthogonal Procrustes rotation + global scale from paired hidden states."""
    x = np.asarray(x_donor, dtype=np.float64)
    y = np.asarray(y_recipient, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got shapes {x.shape} and {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Sample count mismatch: {x.shape[0]} vs {y.shape[0]}")
    n_samples, d_donor = x.shape
    _, d_recipient = y.shape
    if n_samples < 2:
        raise ValueError("Need at least 2 calibration samples to fit Procrustes.")

    mu_d = x.mean(axis=0)
    mu_r = y.mean(axis=0)
    x_c = x - mu_d
    y_c = y - mu_r

    donor_pca = None
    recipient_pca = None
    subspace_rot = None
    donor_var_explained = 1.0
    recipient_var_explained = 1.0

    if pca_dim is not None:
        max_k = min(n_samples, d_donor, d_recipient)
        k = min(int(pca_dim), max_k)
        _, s_x, vt_x = np.linalg.svd(x_c, full_matrices=False)
        _, s_y, vt_y = np.linalg.svd(y_c, full_matrices=False)
        donor_pca = vt_x[:k].T
        recipient_pca = vt_y[:k].T

        tot_x = float(np.sum(s_x ** 2)) + 1e-12
        tot_y = float(np.sum(s_y ** 2)) + 1e-12
        donor_var_explained = float(np.sum(s_x[:k] ** 2) / tot_x)
        recipient_var_explained = float(np.sum(s_y[:k] ** 2) / tot_y)

        z_x = x_c @ donor_pca
        z_y = y_c @ recipient_pca

        m_k = z_x.T @ z_y
        u_k, sig_k, vt_k = np.linalg.svd(m_k, full_matrices=False)
        subspace_rot = u_k @ vt_k
        rotation = donor_pca @ subspace_rot @ recipient_pca.T

        x_rot = x_c @ rotation
        scale, s_norm, s_ls = _compute_scale(x_rot, y_c, sig_k, scale_mode)
        effective_pca_dim: Optional[int] = k
    else:
        m = x_c.T @ y_c
        u, sig, vt = np.linalg.svd(m, full_matrices=False)
        rotation = u @ vt
        x_rot = x_c @ rotation
        scale, s_norm, s_ls = _compute_scale(x_rot, y_c, sig, scale_mode)
        effective_pca_dim = None

    y_hat = scale * x_rot + mu_r
    mse = float(np.mean((y_hat - y) ** 2))
    rel_err = float(np.linalg.norm(y_hat - y, ord="fro") / (np.linalg.norm(y_c, ord="fro") + 1e-12))
    pred_c = y_hat - mu_r
    cos = np.sum(pred_c * y_c, axis=1) / (
        (np.linalg.norm(pred_c, axis=1) * np.linalg.norm(y_c, axis=1)) + 1e-12
    )
    mean_cos = float(np.mean(cos))

    fit_stats = {
        "n_samples": int(n_samples),
        "donor_dim": int(d_donor),
        "recipient_dim": int(d_recipient),
        "pca_dim": effective_pca_dim,
        "donor_var_explained": donor_var_explained,
        "recipient_var_explained": recipient_var_explained,
        "scale_chosen": float(scale),
        "scale_norm_match": float(s_norm),
        "scale_least_squares": float(s_ls),
        "calibration_mse": mse,
        "calibration_rel_fro_error": rel_err,
        "calibration_mean_cosine": mean_cos,
    }

    return ProcrustesMap(
        mu_donor=mu_d,
        mu_recipient=mu_r,
        rotation=rotation,
        scale=float(scale),
        scale_mode=scale_mode,
        pca_dim=effective_pca_dim,
        donor_pca=donor_pca,
        recipient_pca=recipient_pca,
        subspace_rotation=subspace_rot,
        fit_stats=fit_stats,
    )


def make_control_map(
    procrustes_map: ProcrustesMap,
    mode: Literal["random_orthogonal", "unrotated_truncate"] = "random_orthogonal",
    seed: int = 42,
) -> ProcrustesMap:
    """Create a norm-matched control map for geometric falsification tests."""
    d_d = procrustes_map.donor_dim
    d_r = procrustes_map.recipient_dim

    if mode == "random_orthogonal":
        rng = np.random.default_rng(seed)
        g = rng.standard_normal((d_d, d_r))
        u, _, vt = np.linalg.svd(g, full_matrices=False)
        r_ctrl = u @ vt
    elif mode == "unrotated_truncate":
        r_ctrl = np.zeros((d_d, d_r), dtype=np.float64)
        m = min(d_d, d_r)
        r_ctrl[np.arange(m), np.arange(m)] = 1.0
    else:
        raise ValueError(f"Unknown control mode: {mode}")

    return ProcrustesMap(
        mu_donor=procrustes_map.mu_donor.copy(),
        mu_recipient=procrustes_map.mu_recipient.copy(),
        rotation=r_ctrl,
        scale=procrustes_map.scale,
        scale_mode=procrustes_map.scale_mode,
        pca_dim=None,
        fit_stats={"control_mode": mode, "seed": seed},
    )


if nn is not None:

    class ProcrustesDistillationLoss(nn.Module):
        """Differentiable Plato's Key hidden-state alignment loss for medical knowledge refinement."""

        def __init__(
            self,
            procrustes_map: ProcrustesMap,
            *,
            use_pca_inputs: bool = True,
            cosine_weight: float = 0.25,
            normalize_by_rms: bool = True,
        ) -> None:
            super().__init__()
            self.use_pca_inputs = use_pca_inputs and (procrustes_map.subspace_rotation is not None)
            self.cosine_weight = float(cosine_weight)
            self.normalize_by_rms = bool(normalize_by_rms)

            self.register_buffer(
                "mu_recipient",
                torch.tensor(procrustes_map.mu_recipient, dtype=torch.float32),
            )
            self.register_buffer("scale", torch.tensor(float(procrustes_map.scale), dtype=torch.float32))

            if self.use_pca_inputs:
                assert procrustes_map.subspace_rotation is not None
                assert procrustes_map.recipient_pca is not None
                proj = procrustes_map.subspace_rotation @ procrustes_map.recipient_pca.T
                self.register_buffer("proj", torch.tensor(proj, dtype=torch.float32))
                self.register_buffer("mu_donor", torch.zeros(1, dtype=torch.float32))
            else:
                self.register_buffer(
                    "proj",
                    torch.tensor(procrustes_map.rotation, dtype=torch.float32),
                )
                self.register_buffer(
                    "mu_donor",
                    torch.tensor(procrustes_map.mu_donor, dtype=torch.float32),
                )

        @torch.no_grad()
        def map_teacher_targets(self, teacher_states: torch.Tensor) -> torch.Tensor:
            t = teacher_states.to(dtype=torch.float32, device=self.proj.device)
            if not self.use_pca_inputs:
                t = t - self.mu_donor
            return self.scale * (t @ self.proj) + self.mu_recipient

        def forward(
            self,
            student_states: torch.Tensor,
            teacher_states: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            token_weights: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            s = student_states.to(dtype=torch.float32)
            target = self.map_teacher_targets(teacher_states).to(device=s.device)
            if not torch.isfinite(target).all():
                raise RuntimeError(
                    "Non-finite values detected in mapped teacher states! "
                    "Ensure cached teacher states use bfloat16/float32 (never float16)."
                )

            if self.normalize_by_rms:
                s_rms = torch.sqrt(torch.mean(target.pow(2), dim=-1, keepdim=True) + 1e-6).clamp_min(1e-3)
                mse_tok = torch.mean(((s - target) / s_rms).pow(2), dim=-1)
            else:
                mse_tok = torch.mean((s - target).pow(2), dim=-1)

            if self.cosine_weight > 0.0:
                cos_tok = 1.0 - F.cosine_similarity(s, target, dim=-1, eps=1e-6)
                loss_tok = mse_tok + self.cosine_weight * cos_tok
            else:
                loss_tok = mse_tok

            weights = torch.ones_like(loss_tok)
            if mask is not None:
                weights = weights * mask.to(dtype=torch.float32, device=s.device)
            if token_weights is not None:
                weights = weights * token_weights.to(dtype=torch.float32, device=s.device)

            denom = weights.sum().clamp_min(1.0)
            return (loss_tok * weights).sum() / denom
