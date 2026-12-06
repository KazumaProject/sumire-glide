"""Sumire Lite 1D-TCN Spatial Encoder with 2D-DCT Spectral Head & Training-Only Aux Kana CTC.

Uses ONLY 5 primitive operations for effortless zero-dependency C++20/NEON deployment:
  1. Conv1d (pointwise & stem)
  2. DepthwiseConv1d (dilated, symmetric padding, stride=1)
  3. LayerNorm
  4. SiLU / Sigmoid (GLU)
  5. Linear / MatMul (DCT spatial projection)

Default Sumire Lite config (hidden_dim=128, num_layers=8, kernel_size=5, dct=8x6):
  ~660K parameters -> FP32 ~2.6 MB -> Per-channel INT8 .sgm ~0.70 MB!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sumire_glide.data_prep.romaji_expander import HIRA_VOCAB_SIZE
from sumire_glide.model.dct_head import DCTSpectralSpatialHead
from sumire_glide.model.features import FEATURE_DIM


@dataclass
class TCNConfig:
    input_dim: int = FEATURE_DIM
    hidden_dim: int = 128
    kernel_size: int = 5
    dilations: Tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4, 8)
    dropout: float = 0.10
    dct_nx: int = 8
    dct_ny: int = 6
    use_aux_kana_head: bool = True
    kana_vocab_size: int = HIRA_VOCAB_SIZE


class TCNBlock(nn.Module):
    """Bidirectional Dilated Depthwise-Separable 1D-TCN block with GLU gating & residual."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.norm = nn.LayerNorm(channels)
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=True,
        )
        # Pointwise expansion to 2*C for Gated Linear Unit (GLU)
        self.pw_in = nn.Conv1d(channels, channels * 2, kernel_size=1, bias=True)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, T, C]
            pad_mask: Optional [B, T] bool tensor (True = valid frame, False = padded).
        """
        residual = x
        h = self.norm(x)
        h = h.transpose(1, 2)  # [B, C, T]
        if pad_mask is not None:
            h = h * pad_mask.unsqueeze(1).to(h.dtype)

        h = self.dw_conv(h)
        h = self.pw_in(h)
        a, b = h.chunk(2, dim=1)
        h = F.silu(a) * torch.sigmoid(b)  # SwiGLU-like smooth gating (pure SiLU + Sigmoid)
        h = self.drop(h)
        h = self.pw_out(h)
        h = h.transpose(1, 2)  # [B, T, C]

        if pad_mask is not None:
            h = h * pad_mask.unsqueeze(-1).to(h.dtype)
        return residual + h


class SumireGlideTCN(nn.Module):
    """Layout-agnostic 1D-TCN encoder for Japanese Romaji QWERTY glide typing."""

    def __init__(self, cfg: Optional[TCNConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or TCNConfig()
        c = self.cfg.hidden_dim

        self.stem_conv = nn.Conv1d(self.cfg.input_dim, c, kernel_size=3, padding=1, bias=True)
        self.stem_norm = nn.LayerNorm(c)

        self.blocks = nn.ModuleList([
            TCNBlock(
                channels=c,
                kernel_size=self.cfg.kernel_size,
                dilation=d,
                dropout=self.cfg.dropout,
            )
            for d in self.cfg.dilations
        ])
        self.final_norm = nn.LayerNorm(c)

        # Primary inference head: Layout-agnostic 2D-DCT Spectral Spatial Head
        self.spatial_head = DCTSpectralSpatialHead(
            hidden_dim=c,
            dct_nx=self.cfg.dct_nx,
            dct_ny=self.cfg.dct_ny,
        )

        # Training-only auxiliary Hiragana CTC head (discarded at export!)
        self.aux_kana_head: Optional[nn.Linear] = (
            nn.Linear(c, self.cfg.kana_vocab_size) if self.cfg.use_aux_kana_head else None
        )
        if self.aux_kana_head is not None:
            # Initialize CTC blank bias > 0 so initial kana loss matches romaji CTC scale
            nn.init.zeros_(self.aux_kana_head.bias)
            self.aux_kana_head.bias.data[0] = 4.5

    def encode(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run TCN backbone: [B, T, 12] -> [B, T, C]."""
        bsz, t_max, _ = feats.shape
        pad_mask: Optional[torch.Tensor] = None
        if lengths is not None:
            idx = torch.arange(t_max, device=feats.device).unsqueeze(0)
            pad_mask = idx < lengths.unsqueeze(1)  # [B, T]

        h = feats.transpose(1, 2)  # [B, 12, T]
        if pad_mask is not None:
            h = h * pad_mask.unsqueeze(1).to(h.dtype)
        h = self.stem_conv(h).transpose(1, 2)  # [B, T, C]
        h = F.silu(self.stem_norm(h))

        for block in self.blocks:
            h = block(h, pad_mask=pad_mask)

        h = self.final_norm(h)
        if pad_mask is not None:
            h = h * pad_mask.unsqueeze(-1).to(h.dtype)
        return h

    def forward(
        self,
        feats: torch.Tensor,
        dct_basis: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        return_aux_kana: bool = False,
    ) -> Dict[str, torch.Tensor]:
        hidden = self.encode(feats, lengths=lengths)
        romaji_logits = self.spatial_head(hidden, dct_basis=dct_basis, key_mask=key_mask)
        out: Dict[str, torch.Tensor] = {"romaji_logits": romaji_logits}
        if return_aux_kana and self.aux_kana_head is not None:
            out["kana_logits"] = self.aux_kana_head(hidden)
        return out

    def count_inference_parameters(self) -> int:
        """Count parameters exported to Sumire Lite (excluding aux_kana_head)."""
        total = 0
        for name, param in self.named_parameters():
            if not name.startswith("aux_kana_head."):
                total += param.numel()
        return total
