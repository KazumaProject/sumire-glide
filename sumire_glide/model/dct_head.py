"""Layout-agnostic 2D-DCT Spectral Spatial Head (FUTO Swipe paradigm).

At each frame t, the encoder predicts:
  1. intention_logit (lambda_t): scalar indicating whether a key transition is intended.
  2. spectral_coeffs (c_t): [nx * ny] cosine-basis coefficients describing the 2D target locus.

At inference time, any QWERTY/custom layout supplies precomputed 2D-DCT key basis vectors
Phi [V, nx * ny] (computed once on layout change), and key logits are obtained by:
  logit_{t, k}     = sigmoid(lambda_t) * (c_t . Phi_k) / sqrt(K) + key_bias
  logit_{t, blank} = -lambda_t + blank_bias
Masked/absent keys (e.g. '-' when absent on layout) receive -1e4.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class DCTSpectralSpatialHead(nn.Module):
    """Maps [B, T, D] encoder hidden states + [B, V, K] DCT basis -> [B, T, V+1] CTC logits."""

    def __init__(
        self,
        hidden_dim: int = 128,
        dct_nx: int = 8,
        dct_ny: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dct_nx = dct_nx
        self.dct_ny = dct_ny
        self.dct_dim = dct_nx * dct_ny

        # Single fused linear layer: outputs [intention_logit (1), spectral_coeffs (K)]
        # Super clean for INT8 export & C++20 NEON!
        self.proj = nn.Linear(hidden_dim, 1 + self.dct_dim)
        self.key_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(self.dct_dim), dtype=torch.float32))
        self.key_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.blank_bias = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        hidden: torch.Tensor,
        dct_basis: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden:    [B, T, D] encoder outputs.
            dct_basis: [B, V, K] or [V, K] precomputed 2D-DCT basis for active layout keys.
            key_mask:  Optional [B, V] or [V] bool mask (True = key exists on layout).

        Returns:
            logits: [B, T, V + 1] where index 0 is CTC blank and 1..V are layout keys.
        """
        out = self.proj(hidden)  # [B, T, 1 + K]
        lam = out[..., 0:1]      # [B, T, 1]
        coeffs = out[..., 1:]    # [B, T, K]

        if dct_basis.dim() == 2:
            # Broadcast shared layout [V, K] across batch
            spatial = torch.einsum("btk,vk->btv", coeffs, dct_basis)
        else:
            spatial = torch.einsum("btk,bvk->btv", coeffs, dct_basis)

        gate = torch.sigmoid(lam)  # [B, T, 1]
        key_logits = gate * (spatial * self.key_scale) + self.key_bias  # [B, T, V]

        if key_mask is not None:
            mask = key_mask
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)  # [1, V]
            key_logits = key_logits.masked_fill(~mask.unsqueeze(1), -1e4)

        blank_logit = -lam + self.blank_bias  # [B, T, 1]
        return torch.cat([blank_logit, key_logits], dim=-1)  # [B, T, 1 + V]
