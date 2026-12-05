"""Regression tests verifying all 6 audit fixes across preprocessing, splits, layers, AWP, and T1."""

from pathlib import Path

import numpy as np
import torch

from aida_nsl.config import ModelConfig
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.data.landmarks_spec import FACE_REF_ANCHORS_80, SLICE_LHAND, SLICE_LIPS, SLICE_POSE, SLICE_RHAND
from aida_nsl.data.preprocessing import compute_kinematic_features
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.models.layers import MaskedBatchNorm1d, grad_reverse
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.awp import AWP
from aida_nsl.training.losses import Track2Loss


def test_absent_hand_produces_zero_hand_lip_distances() -> None:
    rng = np.random.default_rng(77)
    p_norm = rng.normal(size=(16, 80, 3)).astype(np.float32)
    # Zero out left hand completely (one-handed right-hand sign) while face anchors are non-zero
    p_norm[:, SLICE_LHAND, :] = 0.0
    p_norm[:, FACE_REF_ANCHORS_80, :] = np.array([0.0, -1.2, 0.1], dtype=np.float32)

    feat = compute_kinematic_features(p_norm)
    d_hand_lip = feat[:, -30:].reshape(16, 10, 3)
    # First 5 fingertips belong to left hand -> must be strictly 0.0, NOT ~1.2!
    assert np.all(d_hand_lip[:, :5, :] == 0.0)
    # Right hand is active -> non-zero distances
    assert np.all(d_hand_lip[:, 5:, :] > 0.0)


def test_multishot_cv_has_100_percent_train_class_coverage_on_real_t2() -> None:
    data_dir = Path("/home/yayy/My/Codeeeeee/AIDA/aida-2026-nsl-semifinal")
    if not data_dir.exists():
        return
    _, train_t2, _, _ = load_aida_tables(data_dir)
    splits = make_cv_splits(train_t2, n_folds=5, strategy="multishot_cv", seed=42)
    assert len(splits) == 5

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_classes = set(train_t2.iloc[tr_idx]["label_id"].tolist())
        va_classes = set(train_t2.iloc[va_idx]["label_id"].tolist())
        # Every single validation sample's class MUST exist in train, AND all 1,498 classes are in train!
        assert va_classes.issubset(tr_classes), f"Fold {fold_idx} has unseen val classes!"
        assert len(tr_classes) == 1498, f"Fold {fold_idx} dropped classes from train: {len(tr_classes)}"


def test_masked_batchnorm_single_stat_update_and_bf16_safety() -> None:
    mbn = MaskedBatchNorm1d(32)
    mbn.train()
    x = torch.randn(4, 20, 32)
    mask = torch.ones(4, 20, dtype=torch.bool)
    mask[0, 12:] = False

    assert int(mbn.bn.num_batches_tracked.item()) == 0
    out = mbn(x, mask)
    assert int(mbn.bn.num_batches_tracked.item()) == 1, "BatchNorm stats updated more than once!"
    assert torch.all(out[0, 12:] == 0.0)

    # Verify bfloat16 input preserves dtype without index-put mismatch
    x_bf16 = x.to(torch.bfloat16)
    out_bf16 = mbn(x_bf16, mask)
    assert out_bf16.dtype == torch.bfloat16


def test_awp_excludes_norms_and_cosine_scale() -> None:
    cfg = ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, num_heads=4, kernel_size=7, use_cosine_head=True)
    model = Track2Classifier(in_dim=830, num_classes=30, cfg=cfg)
    x = torch.randn(4, 24, 830)
    mask = torch.ones(4, 24, dtype=torch.bool)
    loss = Track2Loss()(model(x, mask), torch.tensor([0, 1, 2, 3]))
    loss.backward()

    bn_before = model.encoder.proj_bn.bn.weight.data.clone()
    scale_before = model.head.logit_scale.data.clone()
    proj_before = model.encoder.proj.weight.data.clone()

    awp = AWP(model, adv_lr=1e-2, adv_eps=5e-2)
    awp.attack_step()

    # Norm weights and temperature scale MUST remain untouched; linear projection MUST be perturbed
    assert torch.equal(model.encoder.proj_bn.bn.weight.data, bn_before)
    assert torch.equal(model.head.logit_scale.data, scale_before)
    assert not torch.allclose(model.encoder.proj.weight.data, proj_before)
    awp.restore()
    assert torch.equal(model.encoder.proj.weight.data, proj_before)


def test_track1_pos_emb_not_in_state_dict_and_expands_dynamically() -> None:
    cfg_small = ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, num_heads=4, kernel_size=7, max_decode_len=32)
    cfg_large = ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, num_heads=4, kernel_size=7, max_decode_len=128)

    m1 = Track1Translator(in_dim=830, vocab_size=50, cfg=cfg_small)
    assert "pos_emb" not in m1.state_dict()

    # Loading into a model configured with different max_decode_len must succeed cleanly
    m2 = Track1Translator(in_dim=830, vocab_size=50, cfg=cfg_large)
    m2.load_state_dict(m1.state_dict(), strict=True)

    # Decoding / teacher-forcing a sequence longer than initial buffer (600 > 512) must expand cleanly
    x = torch.randn(1, 20, 830)
    mask = torch.ones(1, 20, dtype=torch.bool)
    long_tgt = torch.ones(1, 600, dtype=torch.long)
    dec_logits, _, _ = m2(x, mask, long_tgt)
    assert dec_logits.shape == (1, 600, 50)


def test_biometric_scrubbing_erases_static_face_pose_and_preserves_hand_lip() -> None:
    rng = np.random.default_rng(99)
    p_norm = np.zeros((20, 80, 3), dtype=np.float32)
    # Static signer face offset + small mouth motion
    p_norm[:, 42:72, :] = np.array([0.3, -1.1, 0.05], dtype=np.float32) + 0.02 * rng.normal(size=(20, 30, 3)).astype(np.float32)
    p_norm[:, SLICE_POSE, :] = np.array([-0.4, 0.2, 0.1], dtype=np.float32) + 0.01 * rng.normal(size=(20, 8, 3)).astype(np.float32)
    p_norm[:, SLICE_RHAND, :] = np.array([0.2, -0.5, 0.0], dtype=np.float32) + 0.05 * rng.normal(size=(20, 21, 3)).astype(np.float32)

    feat = compute_kinematic_features(p_norm, scrub_biometrics=True)
    p_scrubbed = feat[:, :240].reshape(20, 80, 3)
    d_hand_lip = feat[:, -30:].reshape(20, 10, 3)

    # Lip & pose clip-medians must be erased to 0.0
    assert np.allclose(np.median(p_scrubbed[:, SLICE_LIPS, :], axis=0), 0.0, atol=1e-5)
    assert np.allclose(np.median(p_scrubbed[:, SLICE_POSE, :], axis=0), 0.0, atol=1e-5)
    # Hand-to-lip distances (right hand tips 5..9) must remain strictly > 0.0
    assert np.all(d_hand_lip[:, 5:, :] > 0.1)


def test_grad_reverse_flips_gradient_sign() -> None:
    x = torch.tensor([[1.0, 2.0, -3.0]], requires_grad=True)
    y = grad_reverse(x, lambd=0.5)
    loss = (y * torch.tensor([[2.0, -1.0, 4.0]])).sum()
    loss.backward()
    assert torch.allclose(x.grad, torch.tensor([[-1.0, 0.5, -2.0]]))


def test_temporal_pyramid_pooling_is_padding_invariant() -> None:
    cfg = ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, num_heads=4, kernel_size=7, bidirectional_conv=False)
    model = Track2Classifier(in_dim=830, num_classes=20, cfg=cfg).eval()

    x_unpadded = torch.randn(1, 36, 830)
    m_unpadded = torch.ones(1, 36, dtype=torch.bool)

    x_padded = torch.zeros(1, 80, 830)
    x_padded[:, :36, :] = x_unpadded
    m_padded = torch.zeros(1, 80, dtype=torch.bool)
    m_padded[:, :36] = True

    with torch.no_grad():
        out1 = model(x_unpadded, m_unpadded)
        out2 = model(x_padded, m_padded)
    assert torch.allclose(out1, out2, atol=1e-4)


