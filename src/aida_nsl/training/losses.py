"""Loss functions for Track 2 (Label-Smoothed CE) and Track 1 (Per-Frame Normalized Joint CE + CTC)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Track2Loss(nn.Module):
    """Cross-Entropy with label smoothing (default eps=0.2)."""

    def __init__(self, label_smoothing: float = 0.2) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, targets)


class Track1JointLoss(nn.Module):
    """Joint Sequence-to-Sequence Loss: L_total = L_CE + lambda_ctc * L_CTC_per_frame.

    Normalizes CTCLoss by encoder frame count rather than short target length so L_CTC (~2-5)
    stays balanced on the exact same per-step NLL scale as L_CE (~2-5) instead of exploding ~200x.
    """

    def __init__(
        self,
        pad_id: int = 0,
        ctc_blank_id: int = 0,
        lambda_ctc: float = 0.3,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_ctc = float(lambda_ctc)
        self.ce = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)
        self.ctc = nn.CTCLoss(blank=ctc_blank_id, zero_infinity=True, reduction="none")

    def forward(
        self,
        dec_logits: torch.Tensor,
        tgt_out: torch.Tensor,
        ctc_logits: torch.Tensor,
        enc_lengths: torch.Tensor,
        ctc_targets: torch.Tensor,
        ctc_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_ce = self.ce(dec_logits.reshape(-1, dec_logits.shape[-1]), tgt_out.reshape(-1))
        if self.lambda_ctc <= 0.0:
            l_ctc = l_ce.new_zeros(())
            return l_ce, l_ce, l_ctc

        log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # (T', B, V)
        raw_ctc = self.ctc(log_probs, ctc_targets, enc_lengths.cpu(), ctc_lengths.cpu())  # (B,)
        # Normalize per encoder frame so CTC NLL matches per-token CE NLL magnitude (~1-5)
        denom = enc_lengths.to(raw_ctc.device, dtype=raw_ctc.dtype).clamp(min=1.0)
        l_ctc = (raw_ctc / denom).mean()
        total = l_ce + self.lambda_ctc * l_ctc
        return total, l_ce, l_ctc
