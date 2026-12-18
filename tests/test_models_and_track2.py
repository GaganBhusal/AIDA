"""Tests for Squeezeformer, baselines, causality, AWP, and Track 2 E2E training."""

from pathlib import Path

import torch

from aida_nsl.config import AugConfig, DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.models.layers import CausalDepthwiseConv1d
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.awp import AWP
from aida_nsl.training.losses import Track2Loss
from aida_nsl.training.trainer_track2 import train_track2_cv


def test_causal_depthwise_conv_no_future_leakage() -> None:
    conv = CausalDepthwiseConv1d(channels=16, kernel_size=17)
    conv.eval()
    x1 = torch.randn(2, 30, 16)
    x2 = x1.clone()
    x2[:, 15:, :] += 100.0  # perturb future frames >= 15

    y1 = conv(x1)
    y2 = conv(x2)
    assert torch.allclose(y1[:, :15, :], y2[:, :15, :], atol=1e-6)


def test_backbones_forward_backward_and_awp() -> None:
    for backbone, use_bn in (("squeezeformer", False), ("bilstm", False), ("bilstm", True), ("transformer", False), ("transformer", True)):
        cfg = ModelConfig(
            backbone=backbone, d_model=64, num_stages=2, num_heads=4, kernel_size=7, use_input_bn=use_bn
        )
        model = Track2Classifier(in_dim=830, num_classes=20, cfg=cfg)
        x = torch.randn(4, 40, 830)
        mask = torch.ones(4, 40, dtype=torch.bool)
        mask[1, 25:] = False

        logits = model(x, mask)
        assert logits.shape == (4, 20)

        loss = Track2Loss(label_smoothing=0.2)(logits, torch.tensor([0, 1, 2, 3]))
        loss.backward()

        awp = AWP(model, adv_lr=1e-3, adv_eps=1e-2)
        orig_w = model.head.weight.data.clone()
        awp.attack_step()
        assert not torch.allclose(model.head.weight.data, orig_w)
        awp.restore()
        assert torch.allclose(model.head.weight.data, orig_w)


def test_track2_e2e_smoke_on_real_aida(tmp_path: Path) -> None:
    data_dir = Path("/home/yayy/My/Codeeeeee/AIDA/aida-2026-nsl-semifinal")
    if not data_dir.exists():
        return
    _, train_t2, _, _ = load_aida_tables(data_dir)
    sub_df = train_t2.iloc[:24].copy()

    cfg = ExperimentConfig(
        name="smoke_t2",
        task="track2",
        data=DataConfig(data_dir=str(data_dir), max_seq_len=96, n_folds=2, split_strategy="group_kfold"),
        aug=AugConfig(enabled=True),
        model=ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, num_heads=4, kernel_size=7),
        train=TrainConfig(
            epochs=2,
            batch_size=8,
            awp_enabled=True,
            awp_start_epoch=2,
            output_dir=str(tmp_path / "outputs"),
        ),
    )
    summary = train_track2_cv(cfg, df_override=sub_df, folds_to_run=[0])
    assert "oof_metrics" in summary
    assert 0.0 <= summary["oof_metrics"]["t2_score"] <= 1.0
    assert (tmp_path / "outputs" / "smoke_t2" / "track2" / "fold0_best.pt").exists()
