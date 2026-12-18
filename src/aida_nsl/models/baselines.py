"""Baseline encoders and classical Random Forest baseline for Phase 1 & Phase 2 ablations."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

from aida_nsl.models.layers import MaskedBatchNorm1d


class BiLSTMEncoder(nn.Module):
    """Multi-layer Bidirectional LSTM sequence encoder baseline."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 192,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_input_bn: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.in_bn = MaskedBatchNorm1d(in_dim) if use_input_bn else None
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            d_model,
            d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.in_bn is not None:
            x = self.in_bn(x, mask)
        h = self.proj(x)
        if mask is not None:
            lengths = mask.sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths, batch_first=True, enforce_sorted=False
            )
            out_packed, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                out_packed, batch_first=True, total_length=x.shape[1]
            )
            out = out * mask.unsqueeze(-1).to(out.dtype)
            return out, mask
        out, _ = self.lstm(h)
        return out, mask


class VanillaTransformerEncoder(nn.Module):
    """Standard LayerNorm + GELU Transformer Encoder baseline."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 192,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.2,
        max_len: int = 1024,
        use_input_bn: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.in_bn = MaskedBatchNorm1d(in_dim) if use_input_bn else None
        self.proj = nn.Linear(in_dim, d_model)
        pe = self._build_sinusoidal_pe(max_len, d_model)
        self.register_buffer("pe", pe, persistent=False)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    @staticmethod
    def _build_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        T = x.shape[1]
        if self.in_bn is not None:
            x = self.in_bn(x, mask)
        h = self.proj(x) + self.pe[:, :T, :]
        src_key_padding_mask = (~mask) if mask is not None else None
        h = self.encoder(h, src_key_padding_mask=src_key_padding_mask)
        h = self.norm(h)
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        return h, mask


class StaticRFBaseline:
    """Static mid-frame 42-hand landmark Random Forest baseline (Proposal Ref [1])."""

    def __init__(self, n_estimators: int = 200, seed: int = 42) -> None:
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            n_jobs=-1,
            random_state=seed,
        )

    @staticmethod
    def extract_static_hand_features(sequences: list[np.ndarray]) -> np.ndarray:
        """Take middle frame of the 42 hand landmarks (first 126 dims of normalized coords)."""
        feats = []
        for seq in sequences:
            mid = seq.shape[0] // 2
            feats.append(seq[mid, :126])
        return np.stack(feats, axis=0)

    def fit(self, sequences: list[np.ndarray], labels: np.ndarray) -> None:
        X = self.extract_static_hand_features(sequences)
        self.clf.fit(X, labels)

    def predict(self, sequences: list[np.ndarray]) -> np.ndarray:
        X = self.extract_static_hand_features(sequences)
        return self.clf.predict(X)
