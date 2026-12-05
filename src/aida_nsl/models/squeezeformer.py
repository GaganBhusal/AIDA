"""Hybrid 1D-CNN Stem + 4-Stage Squeezeformer Encoder (BatchNorm + Swish + Causal DWConv)."""

from __future__ import annotations

import torch
import torch.nn as nn

from aida_nsl.models.layers import (
    CausalDepthwiseConv1d,
    DropPath,
    MaskedBatchNorm1d,
    RelativePositionalMHSA,
    TemporalDownsample2x,
)


class _FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, expansion: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = d_model * expansion
        self.net1 = nn.Linear(d_model, hidden)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.net2 = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)
        self.norm = MaskedBatchNorm1d(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.drop1(self.act(self.net1(x)))
        h = self.drop2(self.net2(h))
        return self.norm(h, mask)


class _CausalConvModule(nn.Module):
    def __init__(
        self,
        d_model: int,
        kernel_size: int = 17,
        dropout: float = 0.1,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.pw_in = nn.Linear(d_model, d_model)
        self.act1 = nn.SiLU()
        self.dw = CausalDepthwiseConv1d(d_model, kernel_size=kernel_size, causal=causal)
        self.bn = MaskedBatchNorm1d(d_model)
        self.act2 = nn.SiLU()
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.act1(self.pw_in(x))
        h = self.act2(self.bn(self.dw(h), mask))
        h = self.drop(self.pw_out(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        return h


class SqueezeformerBlock(nn.Module):
    """Squeezeformer block: MHSA -> FFN -> DWConv -> FFN with BatchNorm + Swish + DropPath."""

    def __init__(
        self,
        d_model: int = 192,
        num_heads: int = 8,
        kernel_size: int = 17,
        dropout: float = 0.1,
        drop_path: float = 0.2,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.attn = RelativePositionalMHSA(d_model, num_heads=num_heads, dropout=dropout)
        self.norm_attn = MaskedBatchNorm1d(d_model)
        self.ffn1 = _FeedForwardModule(d_model, expansion=2, dropout=dropout)
        self.conv = _CausalConvModule(d_model, kernel_size=kernel_size, dropout=dropout, causal=causal)
        self.norm_conv = MaskedBatchNorm1d(d_model)
        self.ffn2 = _FeedForwardModule(d_model, expansion=2, dropout=dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm_attn(x + self.drop_path(self.attn(x, mask)), mask)
        x = x + 0.5 * self.drop_path(self.ffn1(x, mask))
        x = self.norm_conv(x + self.drop_path(self.conv(x, mask)), mask)
        x = x + 0.5 * self.drop_path(self.ffn2(x, mask))
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class SqueezeformerEncoder(nn.Module):
    """Per-frame projection + 1D-CNN stem + 4-Stage Squeezeformer with mid-network 2x downsample."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 192,
        num_stages: int = 4,
        kernel_size: int = 17,
        num_heads: int = 8,
        dropout: float = 0.1,
        drop_path: float = 0.2,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Input standardization so coords, velocity, accel, speed, and D_hand_lip are balanced
        self.in_bn = MaskedBatchNorm1d(in_dim)

        # Per-frame projection (Linear + BatchNorm + Swish)
        self.proj = nn.Linear(in_dim, d_model)
        self.proj_bn = MaskedBatchNorm1d(d_model)
        self.proj_act = nn.SiLU()

        # Depthwise 1D-CNN stem
        self.stem_dw = CausalDepthwiseConv1d(d_model, kernel_size=kernel_size, causal=causal)
        self.stem_pw = nn.Linear(d_model, d_model)
        self.stem_bn = MaskedBatchNorm1d(d_model)
        self.stem_act = nn.SiLU()

        # 4-stage Squeezeformer with 2x temporal downsampling midway
        half = max(1, num_stages // 2)
        self.early_blocks = nn.ModuleList(
            [
                SqueezeformerBlock(d_model, num_heads, kernel_size, dropout, drop_path, causal=causal)
                for _ in range(half)
            ]
        )
        self.downsample = TemporalDownsample2x(d_model, kernel_size=5, causal=causal)
        self.late_blocks = nn.ModuleList(
            [
                SqueezeformerBlock(d_model, num_heads, kernel_size, dropout, drop_path, causal=causal)
                for _ in range(num_stages - half)
            ]
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_norm = self.in_bn(x, mask)
        h = self.proj_act(self.proj_bn(self.proj(x_norm), mask))
        h = self.stem_act(self.stem_bn(self.stem_pw(self.stem_dw(h)), mask))
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)

        for blk in self.early_blocks:
            h = blk(h, mask)

        h, mask = self.downsample(h, mask)

        for blk in self.late_blocks:
            h = blk(h, mask)

        return h, mask
