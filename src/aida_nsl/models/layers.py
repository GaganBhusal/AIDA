"""Core sequence layers: Vectorized MaskedBatchNorm1d, CausalDWConv1d, RelPosMHSA, DropPath, Downsample."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    """Identity forward pass, reverses and scales gradients during backprop."""
    return _GradReverseFn.apply(x, lambd)


class DropPath(nn.Module):
    """Stochastic Depth per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class MaskedBatchNorm1d(nn.Module):
    """Vectorized BatchNorm1d over (B, T, C) that ignores padded positions with zero dynamic indexing."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return self.bn(x.transpose(1, 2)).transpose(1, 2)

        if self.training:
            m = mask.unsqueeze(-1).float()  # (B, T, 1)
            count = m.sum()
            if count > 1.5:
                xf = x.float()
                mean = (xf * m).sum(dim=(0, 1)) / count
                diff = (xf - mean) * m
                var = (diff * diff).sum(dim=(0, 1)) / count

                with torch.no_grad():
                    mom = self.bn.momentum if self.bn.momentum is not None else 0.1
                    if self.bn.track_running_stats:
                        unbiased_var = (diff * diff).sum(dim=(0, 1)) / (count - 1.0)
                        self.bn.running_mean.mul_(1.0 - mom).add_(mean * mom)
                        self.bn.running_var.mul_(1.0 - mom).add_(unbiased_var * mom)
                        self.bn.num_batches_tracked.add_(1)

                inv_std = torch.rsqrt(var + self.bn.eps)
                normed = (xf - mean) * inv_std
                if self.bn.affine:
                    normed = normed * self.bn.weight.float() + self.bn.bias.float()
                return (normed * m).to(x.dtype)
            return x * mask.unsqueeze(-1).to(x.dtype)

        out = self.bn(x.transpose(1, 2)).transpose(1, 2)
        return (out * mask.unsqueeze(-1).to(out.dtype)).to(x.dtype)


class CausalDepthwiseConv1d(nn.Module):
    """Depthwise 1D convolution: causal left-padded by default, or symmetric when causal=False."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 17,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.causal = causal
        total_pad = (kernel_size - 1) * dilation
        if causal:
            self.left_pad = total_pad
            self.right_pad = 0
        else:
            self.left_pad = total_pad // 2
            self.right_pad = total_pad - self.left_pad
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=channels,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        if self.left_pad > 0 or self.right_pad > 0:
            xt = F.pad(xt, (self.left_pad, self.right_pad))
        return self.conv(xt).transpose(1, 2)


class TemporalDownsample2x(nn.Module):
    """2x temporal downsampling layer reducing T -> ceil(T/2)."""

    def __init__(self, d_model: int, kernel_size: int = 5, causal: bool = True) -> None:
        super().__init__()
        self.dw = CausalDepthwiseConv1d(d_model, kernel_size=kernel_size, stride=2, causal=causal)
        self.pw = nn.Linear(d_model, d_model)
        self.norm = MaskedBatchNorm1d(d_model)
        self.act = nn.SiLU()

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        out = self.pw(self.dw(x))
        new_mask = mask[:, ::2] if mask is not None else None
        out = self.act(self.norm(out, new_mask))
        return out, new_mask


class RelativePositionalMHSA(nn.Module):
    """Multi-Head Self-Attention with clipped relative positional bias (ONNX-friendly)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_rel_pos: int = 64,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_rel_pos = max_rel_pos
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.rel_bias = nn.Parameter(torch.zeros(2 * max_rel_pos + 1, num_heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        pos = torch.arange(T, device=x.device)
        rel_idx = (pos[:, None] - pos[None, :]).clamp(-self.max_rel_pos, self.max_rel_pos) + self.max_rel_pos
        bias = self.rel_bias[rel_idx].permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias

        if mask is not None:
            key_mask = (~mask).unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(key_mask, -1e4)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj_drop(self.proj(out))
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out
