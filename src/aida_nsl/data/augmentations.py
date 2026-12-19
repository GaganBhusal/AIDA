"""Landmark-space regularizers & augmentations (applied prior to kinematic derivatives)."""

from __future__ import annotations

import math

import numpy as np

from aida_nsl.config import AugConfig
from aida_nsl.data.landmarks_spec import (
    ALL_FINGER_GROUPS_80,
    SLICE_EYE_NOSE,
    SLICE_LHAND,
    SLICE_LIPS,
    SLICE_RHAND,
)
from aida_nsl.data.preprocessing import canonicalize_dominant_hand_80, mirror_landmarks_80


def dominant_hand_mirror_80(
    p_norm: np.ndarray,
    rng: np.random.Generator,
    canonicalize_dominant: bool = False,
    random_mirror_prob: float = 0.0,
) -> np.ndarray:
    """Optional chirality canonicalization + controlled random mirror augmentation."""
    out = canonicalize_dominant_hand_80(p_norm) if canonicalize_dominant else p_norm
    if random_mirror_prob > 0.0 and rng.random() < random_mirror_prob:
        out = mirror_landmarks_80(out, x_center=0.0)
    return out


def resample_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Temporally resample a (T, K, C) sequence to target_len via vectorized linear interpolation."""
    T = seq.shape[0]
    if T == target_len or T == 0:
        return seq.copy()
    if T == 1:
        return np.repeat(seq, target_len, axis=0)

    ever_absent = np.all(seq == 0.0, axis=(0, -1))
    pos = np.linspace(0.0, float(T - 1), target_len, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0.astype(np.float32))[:, None, None]
    out = (1.0 - w) * seq[i0] + w * seq[i1]
    if np.any(ever_absent):
        out[:, ever_absent, :] = 0.0
    return out.astype(np.float32)


def temporal_windowed_warp(
    p_norm: np.ndarray,
    rng: np.random.Generator,
    min_len: int = 24,
    max_len: int = 384,
    speed_range: float = 0.20,
) -> np.ndarray:
    """Perturb sequence speed by +/- speed_range around true length T (within [min_len, max_len])."""
    T = p_norm.shape[0]
    factor = float(rng.uniform(1.0 - speed_range, 1.0 + speed_range))
    target_len = int(np.clip(round(T * factor), min_len, max_len))
    return resample_sequence(p_norm, target_len)


def spatial_affine_jitter(
    p_norm: np.ndarray,
    rng: np.random.Generator,
    max_rot_deg: float = 8.0,
    scale_range: float = 0.10,
) -> np.ndarray:
    """Apply small 2D in-plane camera rotation and body-scale jitter, preserving absent 0.0 points."""
    absent = np.all(p_norm == 0.0, axis=-1)
    theta = math.radians(float(rng.uniform(-max_rot_deg, max_rot_deg)))
    scale = float(rng.uniform(1.0 - scale_range, 1.0 + scale_range))
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    out = p_norm.copy()
    x = p_norm[..., 0]
    y = p_norm[..., 1]
    out[..., 0] = scale * (x * cos_t - y * sin_t)
    out[..., 1] = scale * (x * sin_t + y * cos_t)
    out[..., 2] = scale * out[..., 2]
    if np.any(absent):
        out[absent] = 0.0
    return out


def resting_hand_dropout(
    p_norm: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.35,
) -> np.ndarray:
    """Randomly zero a low-energy stationary hand to match waist-cropped signers."""
    if p_norm.shape[0] < 4 or rng.random() >= prob:
        return p_norm
    lh = p_norm[:, SLICE_LHAND, :2]
    rh = p_norm[:, SLICE_RHAND, :2]
    l_energy = float(np.sum(np.linalg.norm(np.diff(lh, axis=0), axis=-1)))
    r_energy = float(np.sum(np.linalg.norm(np.diff(rh, axis=0), axis=-1)))
    out = p_norm
    if l_energy > 0.0 and l_energy < r_energy * 0.20:
        out = p_norm.copy()
        out[:, SLICE_LHAND, :] = 0.0
    elif r_energy > 0.0 and r_energy < l_energy * 0.20:
        out = p_norm.copy()
        out[:, SLICE_RHAND, :] = 0.0
    return out


def finger_dropout_and_mask(
    p_norm: np.ndarray,
    rng: np.random.Generator,
    finger_prob: float = 0.35,
    max_dropped_fingers: int = 2,
    face_mask_prob: float = 0.2,
) -> np.ndarray:
    """Zero 1-2 fingers or face landmarks across short temporal windows."""
    T = p_norm.shape[0]
    if T < 4:
        return p_norm
    out = p_norm.copy()

    if rng.random() < finger_prob and max_dropped_fingers > 0:
        n_drop = int(rng.integers(1, max_dropped_fingers + 1))
        chosen = rng.choice(len(ALL_FINGER_GROUPS_80), size=n_drop, replace=False)
        win_len = max(1, int(T * rng.uniform(0.10, 0.25)))
        t0 = int(rng.integers(0, max(1, T - win_len + 1)))
        for idx in chosen:
            out[t0 : t0 + win_len, ALL_FINGER_GROUPS_80[idx], :] = 0.0

    if rng.random() < face_mask_prob:
        win_len = max(1, int(T * rng.uniform(0.10, 0.25)))
        t0 = int(rng.integers(0, max(1, T - win_len + 1)))
        if rng.random() < 0.5:
            out[t0 : t0 + win_len, SLICE_LIPS, :] = 0.0
        else:
            out[t0 : t0 + win_len, SLICE_EYE_NOSE, :] = 0.0
    return out


def same_class_part_cutmix(
    p_a: np.ndarray,
    p_b: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Swap hand trajectories or lip contours from same-class sample p_b into p_a."""
    T = p_a.shape[0]
    if T < 4 or p_b.shape[0] < 2:
        return p_a
    p_b_aligned = resample_sequence(p_b, T)
    out = p_a.copy()
    win_len = max(2, int(T * rng.uniform(0.25, 0.65)))
    t0 = int(rng.integers(0, max(1, T - win_len + 1)))
    t1 = t0 + win_len

    mode = int(rng.integers(0, 3))
    if mode == 0:
        out[t0:t1, SLICE_LHAND, :] = p_b_aligned[t0:t1, SLICE_LHAND, :]
        out[t0:t1, SLICE_RHAND, :] = p_b_aligned[t0:t1, SLICE_RHAND, :]
    elif mode == 1:
        out[t0:t1, SLICE_LIPS, :] = p_b_aligned[t0:t1, SLICE_LIPS, :]
    else:
        out[t0:t1, SLICE_LHAND, :] = p_b_aligned[t0:t1, SLICE_LHAND, :]
        out[t0:t1, SLICE_RHAND, :] = p_b_aligned[t0:t1, SLICE_RHAND, :]
        out[t0:t1, SLICE_LIPS, :] = p_b_aligned[t0:t1, SLICE_LIPS, :]
    return out


def apply_augmentations_80(
    p_norm: np.ndarray,
    cfg: AugConfig,
    rng: np.random.Generator,
    partner_same_class: np.ndarray | None = None,
) -> np.ndarray:
    """Apply landmark-space train-time augmentations in canonical order."""
    if not cfg.enabled:
        return p_norm

    out = p_norm
    if cfg.random_mirror_prob > 0.0 and rng.random() < cfg.random_mirror_prob:
        out = mirror_landmarks_80(out, x_center=0.0)

    if partner_same_class is not None and rng.random() < cfg.part_cutmix_prob:
        out = same_class_part_cutmix(out, partner_same_class, rng)

    if cfg.affine_jitter_prob > 0.0 and rng.random() < cfg.affine_jitter_prob:
        out = spatial_affine_jitter(out, rng, max_rot_deg=cfg.max_rot_deg, scale_range=cfg.scale_jitter_range)

    out = resting_hand_dropout(out, rng, prob=cfg.resting_hand_drop_prob)

    if rng.random() < cfg.temporal_warp_prob:
        out = temporal_windowed_warp(
            out,
            rng=rng,
            min_len=cfg.min_warp_len,
            max_len=cfg.max_warp_len,
            speed_range=cfg.speed_perturb_range,
        )

    out = finger_dropout_and_mask(
        out,
        rng=rng,
        finger_prob=cfg.finger_dropout_prob,
        max_dropped_fingers=cfg.max_dropped_fingers,
        face_mask_prob=cfg.face_mask_prob,
    )
    return out.astype(np.float32)
