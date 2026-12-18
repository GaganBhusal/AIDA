"""Track 2 Isolated Sign Recognition Model & shared backbone factory."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from aida_nsl.config import ModelConfig
from aida_nsl.models.baselines import BiLSTMEncoder, VanillaTransformerEncoder
from aida_nsl.models.finals_encoders import QuartzNetEncoder, RegionSTGCNEncoder
from aida_nsl.models.layers import grad_reverse
from aida_nsl.models.squeezeformer import SqueezeformerEncoder


def build_encoder(in_dim: int, cfg: ModelConfig) -> nn.Module:
    """Instantiate the configured temporal backbone."""
    if cfg.backbone in {"quartznet", "region_stgcn"}:
        encoder = QuartzNetEncoder if cfg.backbone == "quartznet" else RegionSTGCNEncoder
        return encoder(in_dim, cfg.d_model, cfg.num_stages, cfg.kernel_size, cfg.dropout)
    if cfg.backbone == "squeezeformer":
        return SqueezeformerEncoder(
            in_dim=in_dim,
            d_model=cfg.d_model,
            num_stages=cfg.num_stages,
            kernel_size=cfg.kernel_size,
            num_heads=cfg.num_heads,
            dropout=0.1,
            drop_path=cfg.drop_path,
            causal=not cfg.bidirectional_conv,
        )
    if cfg.backbone == "bilstm":
        return BiLSTMEncoder(
            in_dim=in_dim,
            d_model=cfg.d_model,
            num_layers=2,
            dropout=0.2,
            use_input_bn=cfg.use_input_bn,
        )
    if cfg.backbone == "transformer":
        return VanillaTransformerEncoder(
            in_dim=in_dim,
            d_model=cfg.d_model,
            num_layers=cfg.num_stages,
            num_heads=cfg.num_heads,
            dropout=0.2,
            use_input_bn=cfg.use_input_bn,
        )
    raise ValueError(f"Unknown backbone: {cfg.backbone}")


class CosineClassifierHead(nn.Module):
    """L2-normalized cosine similarity classifier with learnable temperature scale."""

    def __init__(self, in_features: int, num_classes: int, init_scale: float = 20.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.logit_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1, eps=1e-6)
        w_norm = F.normalize(self.weight, p=2, dim=-1, eps=1e-6)
        scale = self.logit_scale.clamp(min=1.0, max=64.0)
        return F.linear(x_norm, w_norm) * scale


class Track2Classifier(nn.Module):
    """Encoder + Temporal Pyramid & Attentive Pooling + Cosine/Linear Head + GRL Signer Head."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        cfg: ModelConfig,
        num_signers: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = build_encoder(in_dim, cfg)
        self.attn_pool = nn.Linear(cfg.d_model, 1)
        # 4 pooled views: [Start 1/3, Mid 1/3, End 1/3, Attentive Pool] -> preserves temporal order
        self.pool_proj = nn.Sequential(
            nn.Linear(cfg.d_model * 4, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
        )
        self.dropout = nn.Dropout(cfg.dropout)
        if cfg.use_cosine_head:
            self.head: nn.Module = CosineClassifierHead(
                cfg.d_model, num_classes, init_scale=cfg.cosine_scale
            )
        else:
            self.head = nn.Linear(cfg.d_model, num_classes)

        self.signer_head: nn.Module | None = None
        if num_signers > 1:
            self.signer_head = nn.Sequential(
                nn.Linear(cfg.d_model, 64),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_signers),
            )

    @staticmethod
    def _masked_mean(h: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return h.mean(dim=1)
        w = mask.unsqueeze(-1).to(h.dtype)
        return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

    def encode_pooled(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h, out_mask = self.encoder(x, mask)
        B, T, _ = h.shape
        if out_mask is None:
            out_mask = torch.ones((B, T), dtype=torch.bool, device=h.device)

        valid_lens = out_mask.sum(dim=1, keepdim=True).clamp(min=1).float()  # (B, 1)
        pos = torch.arange(T, device=h.device, dtype=torch.float32).unsqueeze(0)  # (1, T)
        rel_pos = pos / valid_lens  # (B, T) in [0, 1) for valid frames

        m_early = out_mask & (rel_pos < (1.0 / 3.0))
        m_mid = out_mask & (rel_pos >= (1.0 / 3.0)) & (rel_pos < (2.0 / 3.0))
        m_late = out_mask & (rel_pos >= (2.0 / 3.0))

        # Safeguard for very short sequences (valid_len < 3) where a third could be empty.
        # Uses pure boolean ops (And/Or/Not) so the graph stays ONNX-Runtime-CPU compatible.
        m_early = m_early | (~m_early.any(dim=1, keepdim=True) & out_mask)
        m_mid = m_mid | (~m_mid.any(dim=1, keepdim=True) & out_mask)
        m_late = m_late | (~m_late.any(dim=1, keepdim=True) & out_mask)

        seg_early = self._masked_mean(h, m_early)
        seg_mid = self._masked_mean(h, m_mid)
        seg_late = self._masked_mean(h, m_late)

        attn_logits = self.attn_pool(h).squeeze(-1).masked_fill(~out_mask, -1e4)
        attn_w = F.softmax(attn_logits, dim=-1).unsqueeze(-1)
        attn_pooled = (h * attn_w).sum(dim=1)

        return self.pool_proj(torch.cat([seg_early, seg_mid, seg_late, attn_pooled], dim=-1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        pooled = self.encode_pooled(x, mask)
        return self.head(self.dropout(pooled))

    def forward_with_signer(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        grl_lambda: float = 1.0,
        return_embedding: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        pooled = self.encode_pooled(x, mask)
        sign_logits = self.head(self.dropout(pooled))
        signer_logits = (
            self.signer_head(grad_reverse(pooled, grl_lambda))
            if self.signer_head is not None
            else None
        )
        if return_embedding:
            return sign_logits, signer_logits, pooled
        return sign_logits, signer_logits
