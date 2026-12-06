"""Neural Trajectory Synthesizers (Colab L4/A100) for Zero-Human-Collection Training & Testing.

Two architecturally distinct synthesizers to completely eliminate simulator overfitting:
  1. Generator A (`TransformerCVAESynthesizer`):
     - Trained ONLY on futo-org/swipe.futo.org Train Users (80%).
     - Generates realistic human-like Japanese Romaji training trajectories from key sequences.
  2. Generator B (`BiGRUMDNSynthesizer`):
     - Trained ONLY on futo-org/swipe.futo.org Holdout Users (20%) — disjoint real humans!
     - Used EXCLUSIVELY to generate the independent Track 2 Japanese evaluation benchmark
       after Evaluator Calibration verifies its WER/kinematics match real holdout humans.

Both models predict per-frame normalized trajectory offsets + durations relative to a
linearly interpolated key-center guide path, which makes convergence fast (~15-20 min on L4/A100)
and prevents content drift (the trajectory stays anchored to the intended Romaji key sequence
while learning realistic human curvature, corner-cutting, overshoot, and speed profiles!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sumire_glide.synth.layout_aug import CHAR_TO_ID


def build_key_guide_path(
    romaji: str,
    key_coords: np.ndarray,
    n_frames: int,
) -> np.ndarray:
    """Build a [n_frames, 3] guide sequence: (guide_x, guide_y, normalized_progress)."""
    pts = [key_coords[CHAR_TO_ID[ch] - 1] for ch in romaji.lower() if ch in CHAR_TO_ID]
    if len(pts) < 2:
        p0 = pts[0] if pts else np.array([0.5, 0.5], dtype=np.float32)
        pts = [p0, p0]
    arr = np.stack(pts, axis=0).astype(np.float32)  # [M, 2]
    t_ctrl = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
    t_grid = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    gx = np.interp(t_grid, t_ctrl, arr[:, 0])
    gy = np.interp(t_grid, t_ctrl, arr[:, 1])
    return np.stack([gx, gy, t_grid], axis=-1).astype(np.float32)


class TransformerCVAESynthesizer(nn.Module):
    """Generator A (Training): Conditional Transformer-CVAE mapping key guide -> real human path."""

    def __init__(
        self,
        d_model: int = 128,
        latent_dim: int = 24,
        nhead: int = 4,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim

        # Posterior encoder q(z | real_xy, dt, guide) — training only
        self.post_in = nn.Linear(6, d_model)
        post_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, batch_first=True
        )
        self.post_enc = nn.TransformerEncoder(post_layer, num_layers=2)
        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)

        # Conditional generator p(xy_residual, log_dt | guide, z)
        self.gen_in = nn.Linear(3 + latent_dim, d_model)
        gen_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, batch_first=True
        )
        self.gen_net = nn.TransformerEncoder(gen_layer, num_layers=num_layers)
        self.gen_out = nn.Linear(d_model, 3)  # (dx_from_guide, dy_from_guide, log_dt_ms)

    def forward(
        self,
        guide: torch.Tensor,
        real_xy: torch.Tensor,
        real_log_dt: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training forward pass returning (pred_xy, pred_log_dt, mu, logvar)."""
        x_post = torch.cat([guide, real_xy, real_log_dt.unsqueeze(-1)], dim=-1)  # [B, T, 6]
        h_post = self.post_enc(self.post_in(x_post), src_key_padding_mask=pad_mask)
        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).float()
            pooled = (h_post * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h_post.mean(dim=1)

        mu = self.to_mu(pooled)
        logvar = self.to_logvar(pooled).clamp(-6.0, 2.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

        pred_xy, pred_log_dt = self.decode(guide, z, pad_mask=pad_mask)
        return pred_xy, pred_log_dt, mu, logvar

    def decode(
        self,
        guide: torch.Tensor,
        z: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_rep = z.unsqueeze(1).expand(-1, guide.size(1), -1)
        h = self.gen_net(self.gen_in(torch.cat([guide, z_rep], dim=-1)), src_key_padding_mask=pad_mask)
        out = self.gen_out(h)
        pred_xy = guide[..., :2] + 0.25 * torch.tanh(out[..., :2])
        pred_log_dt = out[..., 2].clamp(1.5, 4.5)  # exp(1.5..4.5) ~ 4.5..90 ms
        return pred_xy, pred_log_dt

    @torch.no_grad()
    def sample(self, guide: torch.Tensor, temp: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.randn(guide.size(0), self.latent_dim, device=guide.device) * temp
        pred_xy, pred_log_dt = self.decode(guide, z)
        dt_ms = torch.exp(pred_log_dt)
        dt_ms[:, 0] = 0.0
        return pred_xy, dt_ms


class BiGRUMDNSynthesizer(nn.Module):
    """Generator B (Independent Eval): BiGRU + Mixture Density Network trained on Holdout Users 20%."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_mixtures: int = 4,
    ) -> None:
        super().__init__()
        self.num_mixtures = num_mixtures
        self.gru = nn.GRU(
            input_size=3,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        # Per-mixture: pi (1), mu_x, mu_y, mu_ldt (3), log_sx, log_sy, log_sldt (3) = 7 * K
        self.mdn_head = nn.Linear(hidden_dim * 2, num_mixtures * 7)

    def forward(self, guide: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, _ = self.gru(guide)
        raw = self.mdn_head(h).view(guide.size(0), guide.size(1), self.num_mixtures, 7)
        pi_logits = raw[..., 0]
        mu = raw[..., 1:4]
        # Anchor x, y means around guide coordinates
        mu_xy = guide[..., :2].unsqueeze(2) + 0.25 * torch.tanh(mu[..., :2])
        mu_ldt = mu[..., 2:3].clamp(1.5, 4.5)
        means = torch.cat([mu_xy, mu_ldt], dim=-1)
        stds = torch.exp(raw[..., 4:7].clamp(-5.0, -0.5))
        return pi_logits, means, stds

    def mdn_loss(
        self,
        guide: torch.Tensor,
        target_xy: torch.Tensor,
        target_log_dt: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pi_logits, means, stds = self.forward(guide)
        target = torch.cat([target_xy, target_log_dt.unsqueeze(-1)], dim=-1).unsqueeze(2)  # [B, T, 1, 3]
        log_pi = F.log_softmax(pi_logits, dim=-1)  # [B, T, K]
        z = (target - means) / stds
        log_gauss = -0.5 * (z * z + 2.0 * torch.log(stds) + math.log(2.0 * math.pi)).sum(dim=-1)
        nll = -torch.logsumexp(log_pi + log_gauss, dim=-1)  # [B, T]
        if valid_mask is not None:
            return (nll * valid_mask.float()).sum() / valid_mask.float().sum().clamp(min=1.0)
        return nll.mean()

    @torch.no_grad()
    def sample(self, guide: torch.Tensor, noise_scale: float = 0.65) -> Tuple[torch.Tensor, torch.Tensor]:
        pi_logits, means, stds = self.forward(guide)
        # Pick one consistent mixture component per trajectory for smooth human style
        traj_pi = F.softmax(pi_logits.mean(dim=1), dim=-1)  # [B, K]
        comp = torch.multinomial(traj_pi, num_samples=1).squeeze(-1)  # [B]
        bsz = guide.size(0)
        b_idx = torch.arange(bsz, device=guide.device)
        m = means[b_idx, :, comp]  # [B, T, 3]
        s = stds[b_idx, :, comp]
        # Correlated low-frequency noise (smooth hand jitter instead of white frame noise)
        eps = torch.randn_like(m) * noise_scale
        if eps.size(1) >= 5:
            eps = F.avg_pool1d(eps.transpose(1, 2), kernel_size=5, stride=1, padding=2).transpose(1, 2)
        sampled = m + s * eps
        xy = sampled[..., :2]
        dt_ms = torch.exp(sampled[..., 2].clamp(1.5, 4.5))
        dt_ms[:, 0] = 0.0
        return xy, dt_ms


def cvae_loss(
    pred_xy: torch.Tensor,
    pred_log_dt: torch.Tensor,
    real_xy: torch.Tensor,
    real_log_dt: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    kl_weight: float = 0.01,
) -> torch.Tensor:
    """Reconstruction (position + velocity + duration) + KL divergence loss."""
    pos_err = F.smooth_l1_loss(pred_xy, real_xy, reduction="none", beta=0.02).sum(dim=-1)
    dt_err = F.smooth_l1_loss(pred_log_dt, real_log_dt, reduction="none", beta=0.1)
    # Velocity smoothness consistency
    vel_pred = pred_xy[:, 1:] - pred_xy[:, :-1]
    vel_real = real_xy[:, 1:] - real_xy[:, :-1]
    vel_err = F.smooth_l1_loss(vel_pred, vel_real, reduction="none", beta=0.01).sum(dim=-1)

    if valid_mask is not None:
        m = valid_mask.float()
        recon = ((pos_err + 0.2 * dt_err) * m).sum() / m.sum().clamp(min=1.0)
        mv = m[:, 1:] * m[:, :-1]
        vel_l = (vel_err * mv).sum() / mv.sum().clamp(min=1.0)
    else:
        recon = (pos_err + 0.2 * dt_err).mean()
        vel_l = vel_err.mean()

    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return recon + 0.5 * vel_l + kl_weight * kl
