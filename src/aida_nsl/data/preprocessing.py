"""Landmark loading, active-hand trim, NaN/zero interpolation, 2D+group-z norm, and kinematics."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from aida_nsl.data.landmarks_spec import (
    FACE_REF_ANCHORS_80,
    FINGERTIPS_80,
    L_SHOULDER_80,
    MIRROR_PERM_543,
    MIRROR_PERM_80,
    POSE_OFFSET,
    R_SHOULDER_80,
    SELECTED_80_INDICES,
    SLICE_EYE_NOSE,
    SLICE_LHAND,
    SLICE_LIPS,
    SLICE_POSE,
    SLICE_RHAND,
)

FeatureMode = Literal["kinematic_80", "coords_80", "raw_543"]

FEATURE_DIMS: dict[str, int] = {
    "kinematic_80": 830,  # 240 + 240 + 240 + 80 + 30
    "coords_80": 240,     # 80 * 3
    "raw_543": 1629,      # 543 * 3
}


def _zero_frames_to_nan(arr: np.ndarray) -> np.ndarray:
    """Convert frames where an entire anatomical block is all zeros into NaN."""
    out = arr.astype(np.float32, copy=True)
    frame_is_zero = np.all(out == 0.0, axis=(-2, -1))
    if np.any(frame_is_zero):
        out[frame_is_zero] = np.nan
    return out


def load_aida_npz(path: str | Path) -> np.ndarray:
    """Load an AIDA .npz archive into canonical (T, 543, 3) float32 with NaNs for missing parts.

    Canonical 543 order: [face (468), left_hand (21), pose (33), right_hand (21)].
    """
    with np.load(path) as archive:
        face = _zero_frames_to_nan(archive["face"][..., :3])
        left_hand = _zero_frames_to_nan(archive["left_hand"][..., :3])
        pose = _zero_frames_to_nan(archive["pose"][..., :3])
        right_hand = _zero_frames_to_nan(archive["right_hand"][..., :3])
    return np.concatenate([face, left_hand, pose, right_hand], axis=1).astype(np.float32)


def trim_inactive_edge_frames(
    seq_543: np.ndarray,
    margin: int = 4,
    min_len: int = 16,
) -> np.ndarray:
    """Trim leading/trailing frames where both hands are completely undetected."""
    T = seq_543.shape[0]
    if T <= min_len:
        return seq_543
    lh_valid = ~np.isnan(seq_543[:, 468, 0])
    rh_valid = ~np.isnan(seq_543[:, 522, 0])
    active = lh_valid | rh_valid
    if not np.any(active):
        return seq_543
    idx = np.where(active)[0]
    start = max(0, int(idx[0]) - margin)
    end = min(T, int(idx[-1]) + margin + 1)
    if end - start < min_len:
        return seq_543
    return seq_543[start:end]


def filter_to_80(landmarks_543: np.ndarray) -> np.ndarray:
    """Select the 80 anatomical landmarks from canonical (T, 543, 3) coordinates."""
    return landmarks_543[:, SELECTED_80_INDICES, :].astype(np.float32, copy=True)


def interpolate_nans(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate NaN dropouts along time axis 0.

    Returns:
        interp: (T, K, 3) float32 array with NaNs filled (0.0 if landmark is missing in all frames).
        ever_present: (K,) bool mask indicating whether each landmark appeared in at least 1 frame.
    """
    T, K, C = seq.shape
    out = seq.astype(np.float32, copy=True)
    t_idx = np.arange(T, dtype=np.float32)
    ever_present = np.any(~np.isnan(out).any(axis=-1), axis=0)

    for k in range(K):
        if not ever_present[k]:
            out[:, k, :] = 0.0
            continue
        for c in range(C):
            col = out[:, k, c]
            valid = ~np.isnan(col)
            if valid.all():
                continue
            if not valid.any():
                out[:, k, c] = 0.0
            else:
                out[:, k, c] = np.interp(t_idx, t_idx[valid], col[valid])
    return out, ever_present


def normalize_body_frame(
    seq: np.ndarray,
    ever_present: np.ndarray,
    l_shoulder_idx: int = L_SHOULDER_80,
    r_shoulder_idx: int = R_SHOULDER_80,
    eps: float = 1e-4,
) -> np.ndarray:
    """Center (x, y) at 2D mid-shoulder, scale by clip-median 2D inter-shoulder distance,
    and normalize z independently per anatomical group (preventing pose z from corrupting hand/face z).
    """
    out = seq.astype(np.float32, copy=True)
    K = out.shape[1]
    l_sh = out[:, l_shoulder_idx, :2]
    r_sh = out[:, r_shoulder_idx, :2]

    both_sh_present = bool(ever_present[l_shoulder_idx] and ever_present[r_shoulder_idx])
    if both_sh_present:
        mid_xy = 0.5 * (l_sh + r_sh)  # (T, 2)
        dists_2d = np.linalg.norm(l_sh - r_sh, axis=-1)  # (T,)
        scale = max(float(np.median(dists_2d)), eps)
        out[..., :2] = (out[..., :2] - mid_xy[:, None, :]) / scale

        if K == 80:
            # Group-wise z centering so hip-centered pose.z does not corrupt wrist-rel hand.z or nose-rel face.z
            mid_z_pose = 0.5 * (out[:, l_shoulder_idx, 2] + out[:, r_shoulder_idx, 2])
            out[:, SLICE_POSE, 2] = (out[:, SLICE_POSE, 2] - mid_z_pose[:, None]) / scale
            if ever_present[0]:  # Left wrist
                out[:, SLICE_LHAND, 2] = (out[:, SLICE_LHAND, 2] - out[:, 0:1, 2]) / scale
            if ever_present[21]:  # Right wrist
                out[:, SLICE_RHAND, 2] = (out[:, SLICE_RHAND, 2] - out[:, 21:22, 2]) / scale
            if ever_present[62]:  # Nose tip
                face_z0 = out[:, 62:63, 2]
                out[:, SLICE_LIPS, 2] = (out[:, SLICE_LIPS, 2] - face_z0) / scale
                out[:, SLICE_EYE_NOSE, 2] = (out[:, SLICE_EYE_NOSE, 2] - face_z0) / scale
        else:
            mid_z = 0.5 * (out[:, l_shoulder_idx, 2] + out[:, r_shoulder_idx, 2])
            out[..., 2] = (out[..., 2] - mid_z[:, None]) / scale
    else:
        valid = out[:, ever_present, :]
        if valid.size > 0:
            center = np.mean(valid, axis=(0, 1), keepdims=True)
            std = max(float(np.std(valid)), eps)
            out = (out - center) / std

    # Keep permanently missing landmarks strictly at 0.0
    if not np.all(ever_present):
        out[:, ~ever_present, :] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def mirror_landmarks_80(seq_80: np.ndarray, x_center: float = 0.0) -> np.ndarray:
    """Horizontally mirror an 80-point sequence, preserving exact 0.0 for absent landmarks."""
    absent = np.all(seq_80 == 0.0, axis=-1)
    out = seq_80.copy()
    out[..., 0] = (2.0 * x_center) - out[..., 0]
    out[absent] = 0.0
    return out[:, MIRROR_PERM_80, :]


def mirror_landmarks_543(seq_543: np.ndarray, x_center: float = 0.0) -> np.ndarray:
    """Horizontally mirror a 543-point sequence, preserving exact 0.0 for absent landmarks."""
    absent = np.all(seq_543 == 0.0, axis=-1)
    out = seq_543.copy()
    out[..., 0] = (2.0 * x_center) - out[..., 0]
    out[absent] = 0.0
    return out[:, MIRROR_PERM_543, :]


def canonicalize_dominant_hand_80(p_norm: np.ndarray) -> np.ndarray:
    """Deterministically flip left-dominant sequences to right-dominant."""
    if p_norm.shape[0] < 2:
        return p_norm
    l_hand = p_norm[:, SLICE_LHAND, :2]
    r_hand = p_norm[:, SLICE_RHAND, :2]
    l_energy = float(np.sum(np.linalg.norm(np.diff(l_hand, axis=0), axis=-1)))
    r_energy = float(np.sum(np.linalg.norm(np.diff(r_hand, axis=0), axis=-1)))
    if l_energy > r_energy * 1.15:
        return mirror_landmarks_80(p_norm, x_center=0.0)
    return p_norm


def compute_kinematic_features(
    p_norm: np.ndarray,
    scrub_biometrics: bool = False,
) -> np.ndarray:
    """Compute composite kinematic vector X_t = [P_t, dP_t, d2P_t, ||dP_t||_2, D_hand_lip_2d(t)].

    Computes D_hand_lip in 2D image-plane (x, y) BEFORE optional biometric scrubbing so true
    hand-to-face proximity is preserved while static signer face/torso/hand-size IDs are erased.
    """
    T = p_norm.shape[0]
    absent = np.all(p_norm == 0.0, axis=-1)  # (T, 80)

    # 2D Euclidean distance in shared normalized (x, y) plane (computed before face scrubbing)
    tips_xy = p_norm[:, FINGERTIPS_80, :2]             # (T, 10, 2)
    anchors_xy = p_norm[:, FACE_REF_ANCHORS_80, :2]    # (T, 3, 2)
    tips_valid = ~absent[:, FINGERTIPS_80]             # (T, 10)
    anchors_valid = ~absent[:, FACE_REF_ANCHORS_80]    # (T, 3)
    pair_valid = tips_valid[:, :, None] & anchors_valid[:, None, :]  # (T, 10, 3)
    raw_dists = np.linalg.norm(tips_xy[:, :, None, :] - anchors_xy[:, None, :, :], axis=-1)
    d_hand_lip = np.where(pair_valid, raw_dists, 0.0).reshape(T, -1).astype(np.float32)  # (T, 30)

    p_feat = p_norm
    if scrub_biometrics:
        p_feat = p_norm.copy()
        # 1. Face (42..71): subtract clip-median per landmark -> preserves lip/brow motion, erases static face ID
        face_slice = slice(42, 72)
        face_pts = p_feat[:, face_slice, :]
        face_present = ~absent[:, face_slice]
        for k_local in range(face_pts.shape[1]):
            if np.any(face_present[:, k_local]):
                med = np.median(face_pts[face_present[:, k_local], k_local, :], axis=0)
                face_pts[face_present[:, k_local], k_local, :] -= med

        # 2. Pose (72..79): erase static torso aspect ratio & shoulder width by subtracting clip-median
        pose_pts = p_feat[:, SLICE_POSE, :]
        pose_present = ~absent[:, SLICE_POSE]
        for k_local in range(pose_pts.shape[1]):
            if np.any(pose_present[:, k_local]):
                med = np.median(pose_pts[pose_present[:, k_local], k_local, :], axis=0)
                pose_pts[pose_present[:, k_local], k_local, :] -= med

        # 3. Hands (0..20, 21..41): preserve wrist body-frame trajectory + palm-scaled finger articulation
        for hand_start in (0, 21):
            hand_present = ~absent[:, hand_start]
            if np.any(hand_present):
                wrist = p_feat[hand_present, hand_start : hand_start + 1, :]
                mid_mcp = p_feat[hand_present, hand_start + 9 : hand_start + 10, :]
                palm_scale = max(float(np.median(np.linalg.norm(mid_mcp - wrist, axis=-1))), 1e-3)
                rel_fingers = (p_feat[hand_present, hand_start + 1 : hand_start + 21, :] - wrist) / (palm_scale * 4.0)
                p_feat[hand_present, hand_start + 1 : hand_start + 21, :] = wrist + rel_fingers

        p_feat[absent] = 0.0

    vel = np.zeros_like(p_feat, dtype=np.float32)
    if T > 1:
        vel[1:] = p_feat[1:] - p_feat[:-1]
        transition_absent = absent[1:] | absent[:-1]
        vel[1:][transition_absent] = 0.0

    acc = np.zeros_like(p_feat, dtype=np.float32)
    if T > 2:
        acc[1:] = vel[1:] - vel[:-1]
        acc[1:][absent[1:]] = 0.0

    speed = np.linalg.norm(vel, axis=-1).astype(np.float32)  # (T, 80)

    feat = np.concatenate(
        [
            p_feat.reshape(T, -1),
            vel.reshape(T, -1),
            acc.reshape(T, -1),
            speed,
            d_hand_lip,
        ],
        axis=-1,
    )
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_features_from_80(
    seq_80: np.ndarray,
    feature_mode: FeatureMode = "kinematic_80",
    canonicalize_chirality: bool = False,
) -> np.ndarray:
    """Preprocess an already-filtered (T, 80, 3) sequence into model-ready features."""
    interp, ever_present = interpolate_nans(seq_80)
    p_norm = normalize_body_frame(interp, ever_present, L_SHOULDER_80, R_SHOULDER_80)
    if canonicalize_chirality:
        p_norm = canonicalize_dominant_hand_80(p_norm)
    if feature_mode == "coords_80":
        return p_norm.reshape(p_norm.shape[0], -1).astype(np.float32)
    if feature_mode == "kinematic_80":
        return compute_kinematic_features(p_norm)
    raise ValueError(f"extract_features_from_80 does not support feature_mode='{feature_mode}'")


def extract_features_from_543(
    seq_543: np.ndarray,
    feature_mode: FeatureMode = "kinematic_80",
    canonicalize_chirality: bool = False,
) -> np.ndarray:
    """Preprocess a canonical (T, 543, 3) sequence into model-ready features."""
    if feature_mode == "raw_543":
        interp, ever_present = interpolate_nans(seq_543)
        p_norm = normalize_body_frame(
            interp,
            ever_present,
            l_shoulder_idx=POSE_OFFSET + 11,
            r_shoulder_idx=POSE_OFFSET + 12,
        )
        return p_norm.reshape(p_norm.shape[0], -1).astype(np.float32)
    return extract_features_from_80(
        filter_to_80(seq_543),
        feature_mode=feature_mode,
        canonicalize_chirality=canonicalize_chirality,
    )
