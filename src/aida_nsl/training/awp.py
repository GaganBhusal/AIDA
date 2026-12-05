"""Adversarial Weight Perturbation (AWP) callback activated after awp_start_epoch."""

from __future__ import annotations

import torch
import torch.nn as nn

_EXCLUDED_SUBSTRINGS = ("bn", "norm", "tok_emb", "lm_head", "logit_scale", "rel_bias", "bias")


class AWP:
    """Perturbs linear/conv weights along normalized gradient ascent while excluding norms/embeddings."""

    def __init__(
        self,
        model: nn.Module,
        adv_param: str = "weight",
        adv_lr: float = 1e-4,
        adv_eps: float = 1e-2,
    ) -> None:
        self.model = model
        self.adv_param = adv_param
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup: dict[str, torch.Tensor] = {}

    @classmethod
    def _should_perturb(cls, name: str, param: nn.Parameter, adv_param: str) -> bool:
        if not param.requires_grad or param.grad is None or param.ndim < 2:
            return False
        if adv_param not in name:
            return False
        lowered = name.lower()
        return not any(tok in lowered for tok in _EXCLUDED_SUBSTRINGS)

    def attack_step(self) -> None:
        e = 1e-6
        for name, param in self.model.named_parameters():
            if not self._should_perturb(name, param, self.adv_param):
                continue
            assert param.grad is not None
            norm1 = torch.norm(param.grad)
            norm2 = torch.norm(param.data.detach())
            if norm1 != 0 and not torch.isnan(norm1):
                r_at = self.adv_lr * param.grad / (norm1 + e) * (norm2 + e)
                self.backup[name] = param.data.clone()
                param.data.add_(r_at)
                eps_val = self.adv_eps * norm2
                min_val = self.backup[name] - eps_val
                max_val = self.backup[name] + eps_val
                param.data.copy_(torch.min(torch.max(param.data, min_val), max_val))

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()
