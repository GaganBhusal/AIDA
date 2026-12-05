"""Unit tests for landmark specification, NaN/zero-block interpolation, invariance, and kinematics."""

from pathlib import Path

import numpy as np

from aida_nsl.data.landmarks_spec import (
    L_SHOULDER_80,
    MIRROR_PERM_80,
    R_SHOULDER_80,
    SELECTED_80_INDICES,
    TOTAL_80_POINTS,
)
from aida_nsl.data.preprocessing import (
    compute_kinematic_features,
    extract_features_from_543,
    extract_features_from_80,
    filter_to_80,
    interpolate_nans,
    load_aida_npz,
    mirror_landmarks_80,
    normalize_body_frame,
)


def test_80_point_spec_and_mirror_involution() -> None:
    assert len(SELECTED_80_INDICES) == TOTAL_80_POINTS == 80
    assert len(set(SELECTED_80_INDICES.tolist())) == 80
    # Double permutation must return identity
    assert np.array_equal(MIRROR_PERM_80[MIRROR_PERM_80], np.arange(80))


def test_double_mirror_restores_coordinates() -> None:
    rng = np.random.default_rng(7)
    seq = rng.normal(size=(25, 80, 3)).astype(np.float32)
    restored = mirror_landmarks_80(mirror_landmarks_80(seq, x_center=0.0), x_center=0.0)
    assert np.allclose(seq, restored, atol=1e-6)


def test_translation_and_scale_invariance() -> None:
    rng = np.random.default_rng(11)
    seq = rng.normal(size=(20, 80, 3)).astype(np.float32)
    seq[:, L_SHOULDER_80, :] = np.array([0.4, 0.5, 0.0], dtype=np.float32)
    seq[:, R_SHOULDER_80, :] = np.array([0.6, 0.5, 0.0], dtype=np.float32)

    ever_present = np.ones(80, dtype=bool)
    norm_orig = normalize_body_frame(seq, ever_present)

    # Shift + scale camera distance
    shifted_scaled = seq * 3.5 + np.array([1.2, -0.7, 0.4], dtype=np.float32)
    norm_shifted = normalize_body_frame(shifted_scaled, ever_present)
    assert np.allclose(norm_orig, norm_shifted, atol=1e-5)


def test_nan_linear_interpolation_and_missing_part() -> None:
    seq = np.zeros((5, 80, 3), dtype=np.float32)
    seq[:, 0, 0] = np.array([0.0, np.nan, 2.0, np.nan, 4.0], dtype=np.float32)
    seq[:, 1, :] = np.nan  # permanently missing landmark

    interp, ever_present = interpolate_nans(seq)
    assert ever_present[0] and not ever_present[1]
    assert np.allclose(interp[:, 0, 0], [0.0, 1.0, 2.0, 3.0, 4.0], atol=1e-6)
    assert np.allclose(interp[:, 1, :], 0.0)


def test_kinematic_vector_shapes_and_finite() -> None:
    rng = np.random.default_rng(19)
    seq_543 = rng.normal(size=(30, 543, 3)).astype(np.float32)
    feat_kin = extract_features_from_543(seq_543, "kinematic_80")
    feat_80 = extract_features_from_543(seq_543, "coords_80")
    feat_543 = extract_features_from_543(seq_543, "raw_543")

    assert feat_kin.shape == (30, 830)
    assert feat_80.shape == (30, 240)
    assert feat_543.shape == (30, 1629)
    assert np.isfinite(feat_kin).all()


def test_real_aida_npz_loading_and_kinematics() -> None:
    sample_dir = Path("/home/yayy/My/Codeeeeee/AIDA/aida-2026-nsl-semifinal/landmark_files")
    if not sample_dir.exists():
        return
    npz_file = next(sample_dir.rglob("*.npz"))
    seq_543 = load_aida_npz(npz_file)
    assert seq_543.ndim == 3 and seq_543.shape[1:] == (543, 3)

    seq_80 = filter_to_80(seq_543)
    assert seq_80.shape[1:] == (80, 3)

    feat = extract_features_from_80(seq_80, "kinematic_80")
    assert feat.shape == (seq_543.shape[0], 830)
    assert np.isfinite(feat).all()
