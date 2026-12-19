"""Configuration dataclasses and YAML loader for AIDA 2026 NSL."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass
class DataConfig:
    data_dir: str = "aida-2026-nsl-semifinal"
    feature_mode: str = "kinematic_80"  # "kinematic_80" | "coords_80" | "raw_543"
    max_seq_len: int = 384
    canonical_len: int = 64  # Resample trimmed clips to uniform speed; <=0 disables
    scrub_signer_biometrics: bool = True
    canonicalize_chirality: bool = False  # Deterministic across train/val/test if True
    n_folds: int = 5
    split_strategy: str = "multishot_cv"  # "multishot_cv" | "group_kfold" | "kfold"
    num_workers: int = 0


@dataclass
class AugConfig:
    enabled: bool = True
    random_mirror_prob: float = 0.0
    temporal_warp_prob: float = 0.7
    min_warp_len: int = 48
    max_warp_len: int = 80
    speed_perturb_range: float = 0.25
    finger_dropout_prob: float = 0.35
    max_dropped_fingers: int = 2
    face_mask_prob: float = 0.2
    part_cutmix_prob: float = 0.3
    affine_jitter_prob: float = 0.5
    max_rot_deg: float = 8.0
    scale_jitter_range: float = 0.10
    resting_hand_drop_prob: float = 0.35


@dataclass
class ModelConfig:
    backbone: str = "squeezeformer"  # "squeezeformer" | "bilstm" | "transformer"
    d_model: int = 192
    num_stages: int = 4
    kernel_size: int = 17
    num_heads: int = 8
    drop_path: float = 0.2
    dropout: float = 0.5
    label_smoothing: float = 0.2
    use_cosine_head: bool = True
    cosine_scale: float = 20.0
    signer_adv_weight: float = 0.5
    consistency_weight: float = 0.5
    bidirectional_conv: bool = False
    use_input_bn: bool = False
    # Track 1 decoder & CTC
    decoder_history_dropout: float = 0.0
    decoder_layers: int = 2
    vocab_size: int = 256
    lambda_ctc: float = 0.3
    max_decode_len: int = 64


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 80
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    use_amp: bool = True
    awp_enabled: bool = True
    awp_start_epoch: int = 50
    awp_lr: float = 1e-4
    awp_eps: float = 1e-2
    ema_decay: float = 0.995
    output_dir: str = "outputs"


@dataclass
class ExperimentConfig:
    name: str = "default"
    task: str = "track2"  # "track2" | "track1"
    data: DataConfig = field(default_factory=DataConfig)
    aug: AugConfig = field(default_factory=AugConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(dc: Any, overrides: dict[str, Any]) -> Any:
    for k, v in overrides.items():
        if not hasattr(dc, k):
            raise ValueError(f"Unknown config field '{k}' for {type(dc).__name__}")
        cur = getattr(dc, k)
        if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
            _merge_dataclass(cur, v)
        else:
            setattr(dc, k, v)
    return dc


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    cfg = ExperimentConfig()
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        _merge_dataclass(cfg, raw)
    if overrides:
        _merge_dataclass(cfg, overrides)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
