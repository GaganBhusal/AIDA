"""Unit tests for landmark augmentations, AIDA dataset loading, and strict GroupKFold."""

from pathlib import Path

import numpy as np
import pandas as pd

from aida_nsl.config import AugConfig, DataConfig
from aida_nsl.data.aida_dataset import (
    NSLIsolatedDataset,
    collate_isolated_batch,
    load_aida_tables,
)
from aida_nsl.data.augmentations import (
    apply_augmentations_80,
    finger_dropout_and_mask,
    same_class_part_cutmix,
    spatial_affine_jitter,
    temporal_windowed_warp,
)
from aida_nsl.data.landmarks_spec import SLICE_LHAND, SLICE_LIPS
from aida_nsl.data.splits import make_cv_splits, verify_no_signer_leakage


def test_temporal_warp_and_finger_dropout_and_cutmix() -> None:
    rng = np.random.default_rng(123)
    seq_a = rng.normal(size=(70, 80, 3)).astype(np.float32)
    seq_b = rng.normal(size=(50, 80, 3)).astype(np.float32) + 5.0

    warped = temporal_windowed_warp(seq_a, rng, min_len=32, max_len=96, speed_range=0.20)
    assert 32 <= warped.shape[0] <= 96
    assert warped.shape[1:] == (80, 3)

    dropped = finger_dropout_and_mask(seq_a, rng, finger_prob=1.0, max_dropped_fingers=2, face_mask_prob=1.0)
    assert (dropped == 0.0).any()

    mixed = same_class_part_cutmix(seq_a, seq_b, rng)
    assert mixed.shape == seq_a.shape
    # At least one of hands or lips must differ from seq_a
    changed = not np.allclose(mixed[:, SLICE_LHAND], seq_a[:, SLICE_LHAND]) or not np.allclose(
        mixed[:, SLICE_LIPS], seq_a[:, SLICE_LIPS]
    )
    assert changed

    aug_cfg = AugConfig()
    full_aug = apply_augmentations_80(seq_a, aug_cfg, rng, partner_same_class=seq_b)
    assert 32 <= full_aug.shape[0] <= 96
    assert np.isfinite(full_aug).all()


def test_group_kfold_zero_signer_leakage() -> None:
    df = pd.DataFrame(
        {
            "sequence_id": [f"s{i}" for i in range(30)],
            "participant_id": [f"p{i % 6}" for i in range(30)],
            "label_id": [i % 5 for i in range(30)],
        }
    )
    splits = make_cv_splits(df, n_folds=5, strategy="group_kfold")
    assert len(splits) == 5
    verify_no_signer_leakage(df, splits)


def test_real_aida_dataset_and_splits() -> None:
    data_dir = Path("/home/yayy/My/Codeeeeee/AIDA/aida-2026-nsl-semifinal")
    if not data_dir.exists():
        return
    t1, t2, test_df, sign_map = load_aida_tables(data_dir)
    assert len(t1) == 231 and len(t2) == 1614 and len(test_df) == 173 and len(sign_map) == 1498

    splits_t2 = make_cv_splits(t2, n_folds=5, strategy="group_kfold")
    verify_no_signer_leakage(t2, splits_t2)

    splits_t1 = make_cv_splits(t1, n_folds=5, strategy="group_kfold")
    verify_no_signer_leakage(t1, splits_t1)

    ds = NSLIsolatedDataset(
        t2.iloc[:8],
        DataConfig(data_dir=str(data_dir), max_seq_len=128),
        aug_cfg=AugConfig(enabled=True),
        is_train=True,
        cache_in_ram=True,
    )
    batch = collate_isolated_batch([ds[i] for i in range(4)])
    assert batch["features"].shape[0] == 4
    assert batch["features"].shape[2] == 830
    assert batch["mask"].shape == batch["features"].shape[:2]
    assert batch["labels"].shape == (4,)

def test_spatial_rotation_preserves_distances_and_missing_landmarks():
    clip = np.random.default_rng(11).normal(size=(4, 80, 3)).astype(np.float32)
    clip[:, 0] = 0
    rotated = spatial_affine_jitter(clip, np.random.default_rng(4), max_rot_deg=30, scale_range=0)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=-1), np.linalg.norm(clip, axis=-1), atol=1e-6)
    assert not rotated[:, 0].any()
