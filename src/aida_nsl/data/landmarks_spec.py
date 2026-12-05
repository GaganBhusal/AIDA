"""Canonical 543-point MediaPipe layout and 80-point anatomical subset.

543-point concatenation order:
    - FaceMesh:    0 .. 467   (468 points)
    - Left Hand:   468 .. 488 (21 points)
    - Pose:        489 .. 521 (33 points)
    - Right Hand:  522 .. 542 (21 points)

80-point selected anatomical subset order:
    - 0  .. 20 : Left Hand (21)
    - 21 .. 41 : Right Hand (21)
    - 42 .. 61 : Lip Contour (20)
    - 62 .. 71 : Eyes, Eyebrows & Nose (10)
    - 72 .. 79 : Upper-Body Pose (8: L/R shoulders, elbows, wrists, hips)
"""

from __future__ import annotations

import numpy as np

# 543-point block offsets
FACE_OFFSET = 0
LHAND_OFFSET = 468
POSE_OFFSET = 489
RHAND_OFFSET = 522
TOTAL_543_POINTS = 543
TOTAL_80_POINTS = 80

# Exact FaceMesh indices for 20 symmetric lip points:
# 4 center-line + 8 symmetric (left, right) pairs = 20
LIP_CENTER_FACE_IDX = [0, 17, 13, 14]
LIP_LR_FACE_PAIRS = [
    (61, 291),
    (39, 269),
    (37, 267),
    (181, 405),
    (84, 314),
    (78, 308),
    (81, 311),
    (88, 318),
]
LIP_FACE_IDX = LIP_CENTER_FACE_IDX + [p for pair in LIP_LR_FACE_PAIRS for p in pair]

# Exact FaceMesh indices for 10 symmetric eye/eyebrow/nose points:
# 2 nose center-line + 4 symmetric (left, right) pairs = 10
EYE_NOSE_CENTER_FACE_IDX = [1, 6]  # nose tip, nose bridge
EYE_NOSE_LR_FACE_PAIRS = [
    (33, 263),   # outer eye corners
    (133, 362),  # inner eye corners
    (70, 300),   # outer/arch eyebrows
    (107, 336),  # inner eyebrows
]
EYE_NOSE_FACE_IDX = EYE_NOSE_CENTER_FACE_IDX + [p for pair in EYE_NOSE_LR_FACE_PAIRS for p in pair]

# Exact MediaPipe Pose indices for 8 upper-body joints (4 symmetric L/R pairs)
POSE_UPPER_LR_PAIRS = [
    (11, 12),  # L/R shoulder
    (13, 14),  # L/R elbow
    (15, 16),  # L/R wrist
    (23, 24),  # L/R hip
]
POSE_UPPER_IDX = [p for pair in POSE_UPPER_LR_PAIRS for p in pair]

# Canonical 543 -> 80 index array
SELECTED_80_INDICES = np.array(
    [LHAND_OFFSET + i for i in range(21)]
    + [RHAND_OFFSET + i for i in range(21)]
    + [FACE_OFFSET + i for i in LIP_FACE_IDX]
    + [FACE_OFFSET + i for i in EYE_NOSE_FACE_IDX]
    + [POSE_OFFSET + i for i in POSE_UPPER_IDX],
    dtype=np.int64,
)
assert len(SELECTED_80_INDICES) == TOTAL_80_POINTS

# Slice constants inside 80-point space
SLICE_LHAND = slice(0, 21)
SLICE_RHAND = slice(21, 42)
SLICE_LIPS = slice(42, 62)
SLICE_EYE_NOSE = slice(62, 72)
SLICE_POSE = slice(72, 80)

# Shoulder indices inside 80-point space (pose pair 11, 12 -> 72, 73)
L_SHOULDER_80 = 72
R_SHOULDER_80 = 73

# Fingertips in 80-point space (MediaPipe hand tip indices: 4, 8, 12, 16, 20)
FINGERTIPS_80 = np.array(
    [4, 8, 12, 16, 20, 21 + 4, 21 + 8, 21 + 12, 21 + 16, 21 + 20],
    dtype=np.int64,
)

# Facial reference anchors in 80-point space:
# nose tip (Face 1 -> 62), upper outer lip center (Face 0 -> 42), lower outer lip center (Face 17 -> 43)
FACE_REF_ANCHORS_80 = np.array([62, 42, 43], dtype=np.int64)

# Finger joint groups (per hand, excluding wrist 0) for FingerDropout
FINGER_JOINTS_LOCAL = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}
ALL_FINGER_GROUPS_80 = [
    np.array(joints, dtype=np.int64) for joints in FINGER_JOINTS_LOCAL.values()
] + [
    np.array([21 + j for j in joints], dtype=np.int64)
    for joints in FINGER_JOINTS_LOCAL.values()
]


def _build_mirror_perm_80() -> np.ndarray:
    perm = np.arange(TOTAL_80_POINTS, dtype=np.int64)
    # Swap left hand (0..20) <-> right hand (21..41)
    for i in range(21):
        perm[i] = 21 + i
        perm[21 + i] = i
    # Swap lip L/R pairs (after 4 center points at 42..45)
    lip_pair_start = 42 + len(LIP_CENTER_FACE_IDX)
    for k in range(len(LIP_LR_FACE_PAIRS)):
        a = lip_pair_start + 2 * k
        b = a + 1
        perm[a], perm[b] = b, a
    # Swap eye/nose L/R pairs (after 2 nose center points at 62..63)
    eye_pair_start = 62 + len(EYE_NOSE_CENTER_FACE_IDX)
    for k in range(len(EYE_NOSE_LR_FACE_PAIRS)):
        a = eye_pair_start + 2 * k
        b = a + 1
        perm[a], perm[b] = b, a
    # Swap upper-body pose L/R pairs (72..79)
    for k in range(len(POSE_UPPER_LR_PAIRS)):
        a = 72 + 2 * k
        b = a + 1
        perm[a], perm[b] = b, a
    return perm


MIRROR_PERM_80 = _build_mirror_perm_80()


def _build_mirror_perm_543() -> np.ndarray:
    """543-point mirror permutation (swaps L/R hands & L/R pose; keeps face x-flipped)."""
    perm = np.arange(TOTAL_543_POINTS, dtype=np.int64)
    for i in range(21):
        perm[LHAND_OFFSET + i] = RHAND_OFFSET + i
        perm[RHAND_OFFSET + i] = LHAND_OFFSET + i
    pose_pairs = [
        (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
        (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
        (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
    ]
    for l_idx, r_idx in pose_pairs:
        perm[POSE_OFFSET + l_idx] = POSE_OFFSET + r_idx
        perm[POSE_OFFSET + r_idx] = POSE_OFFSET + l_idx
    return perm


MIRROR_PERM_543 = _build_mirror_perm_543()
