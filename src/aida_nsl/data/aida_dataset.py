"""Dataset classes, shared RAM clip cache, and dynamic padding collators for AIDA 2026 NSL."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from aida_nsl.config import AugConfig, DataConfig
from aida_nsl.data.augmentations import apply_augmentations_80, resample_sequence
from aida_nsl.data.landmarks_spec import L_SHOULDER_80, POSE_OFFSET, R_SHOULDER_80
from aida_nsl.data.preprocessing import (
    FEATURE_DIMS,
    FeatureMode,
    canonicalize_dominant_hand_80,
    compute_kinematic_features,
    filter_to_80,
    interpolate_nans,
    load_aida_npz,
    normalize_body_frame,
    trim_inactive_edge_frames,
)


def load_aida_tables(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Load train_t1.csv, train_t2.csv, test.csv, and sign_to_prediction_index_map.json."""
    root = Path(data_dir)
    train_t1 = pd.read_csv(root / "train_t1.csv")
    train_t2 = pd.read_csv(root / "train_t2.csv")
    test_df = pd.read_csv(root / "test.csv")
    with open(root / "sign_to_prediction_index_map.json", "r", encoding="utf-8") as f:
        sign_map: dict[str, int] = json.load(f)
    train_t2 = train_t2.copy()
    train_t2["label_id"] = train_t2["sign"].map(sign_map)
    if train_t2["label_id"].isna().any():
        missing = train_t2.loc[train_t2["label_id"].isna(), "sign"].unique().tolist()
        raise ValueError(f"Signs missing from sign_to_prediction_index_map.json: {missing[:5]}")
    train_t2["label_id"] = train_t2["label_id"].astype(int)
    return train_t1, train_t2, test_df, sign_map


def load_normalized_clip(
    npz_path: str | Path,
    feature_mode: FeatureMode = "kinematic_80",
    max_seq_len: int = 384,
    canonical_len: int = 0,
    canonicalize_chirality: bool = False,
) -> np.ndarray:
    """Load .npz, trim dead no-hand edges, normalize, and optionally resample to canonical_len."""
    seq_543 = trim_inactive_edge_frames(load_aida_npz(npz_path))
    if feature_mode == "raw_543":
        interp, ever_present = interpolate_nans(seq_543)
        p_norm = normalize_body_frame(
            interp,
            ever_present,
            l_shoulder_idx=POSE_OFFSET + 11,
            r_shoulder_idx=POSE_OFFSET + 12,
        )
    else:
        seq_80 = filter_to_80(seq_543)
        interp, ever_present = interpolate_nans(seq_80)
        p_norm = normalize_body_frame(interp, ever_present, L_SHOULDER_80, R_SHOULDER_80)
        if canonicalize_chirality:
            p_norm = canonicalize_dominant_hand_80(p_norm)

    if canonical_len > 0:
        p_norm = resample_sequence(p_norm, canonical_len)
    elif p_norm.shape[0] > max_seq_len:
        p_norm = resample_sequence(p_norm, max_seq_len)
    return p_norm.astype(np.float32)


def preload_clip_store(
    df: pd.DataFrame,
    data_cfg: DataConfig,
) -> dict[str, np.ndarray]:
    """Preload all unique .npz paths in df once into RAM for zero-re-read multi-fold CV."""
    root = Path(data_cfg.data_dir)
    mode: FeatureMode = data_cfg.feature_mode  # type: ignore[assignment]
    store: dict[str, np.ndarray] = {}
    for rel_path in df["path"].astype(str).unique():
        store[rel_path] = load_normalized_clip(
            root / rel_path,
            feature_mode=mode,
            max_seq_len=data_cfg.max_seq_len,
            canonical_len=data_cfg.canonical_len,
            canonicalize_chirality=data_cfg.canonicalize_chirality,
        )
    return store


def normalized_clip_to_features(
    p_norm: np.ndarray,
    feature_mode: FeatureMode = "kinematic_80",
    scrub_biometrics: bool = False,
) -> np.ndarray:
    """Convert normalized (T, K, 3) coordinates into (T, F) model features."""
    if feature_mode == "kinematic_80":
        return compute_kinematic_features(p_norm, scrub_biometrics=scrub_biometrics)
    if feature_mode in ("coords_80", "raw_543"):
        return p_norm.reshape(p_norm.shape[0], -1).astype(np.float32)
    raise ValueError(f"Unsupported feature_mode: {feature_mode}")


class _BaseLandmarkDataset(Dataset):
    """Shared RAM-cached landmark loader for AIDA .npz sequences (multi-worker RNG safe)."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_cfg: DataConfig,
        aug_cfg: AugConfig | None = None,
        is_train: bool = False,
        seed: int = 42,
        cache_in_ram: bool = True,
        shared_store: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_cfg.data_dir)
        self.feature_mode: FeatureMode = data_cfg.feature_mode  # type: ignore[assignment]
        self.max_seq_len = data_cfg.max_seq_len
        self.canonical_len = data_cfg.canonical_len
        self.scrub_biometrics = data_cfg.scrub_signer_biometrics
        self.canonicalize_chirality = data_cfg.canonicalize_chirality
        self.aug_cfg = aug_cfg
        self.is_train = is_train
        self.base_seed = seed
        self.feature_dim = FEATURE_DIMS[self.feature_mode]

        if shared_store is not None:
            self._store = shared_store
        elif cache_in_ram:
            self._store = preload_clip_store(self.df, data_cfg)
        else:
            self._store = {}

    def _make_item_rng(self) -> np.random.Generator:
        # Draws a fresh seed from PyTorch's per-worker generator so num_workers > 0 never duplicates augs
        entropy = int(torch.randint(0, 2**31 - 1, (1,)).item())
        return np.random.default_rng((self.base_seed ^ entropy) & 0x7FFFFFFF)

    def _load_idx(self, idx: int) -> np.ndarray:
        rel_path = str(self.df.iloc[idx]["path"])
        if rel_path in self._store:
            return self._store[rel_path]
        return load_normalized_clip(
            self.data_dir / rel_path,
            feature_mode=self.feature_mode,
            max_seq_len=self.max_seq_len,
            canonical_len=self.canonical_len,
            canonicalize_chirality=self.canonicalize_chirality,
        )

    def __len__(self) -> int:
        return len(self.df)


class NSLIsolatedDataset(_BaseLandmarkDataset):
    """Task 2 (Isolated Sign Recognition) dataset."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_cfg: DataConfig,
        aug_cfg: AugConfig | None = None,
        is_train: bool = False,
        seed: int = 42,
        cache_in_ram: bool = True,
        shared_store: dict[str, np.ndarray] | None = None,
        two_view: bool = False,
        offline_views: dict[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__(df, data_cfg, aug_cfg, is_train, seed, cache_in_ram, shared_store)
        self.offline_views = offline_views
        self.two_view = bool(two_view and is_train)
        self.has_labels = "label_id" in self.df.columns
        self._class_to_indices: dict[int, list[int]] = defaultdict(list)
        if self.has_labels:
            for idx, lbl in enumerate(self.df["label_id"].tolist()):
                self._class_to_indices[int(lbl)].append(idx)

    def _build_view(self, raw_p_norm: np.ndarray, idx: int, label_id: int | None) -> np.ndarray:
        p_norm = raw_p_norm
        if self.offline_views is not None:
            variants = self.offline_views[str(self.df.iloc[idx]["path"])]
            pick = self._make_item_rng().integers(len(variants) + 1)
            if pick:
                p_norm = variants[pick - 1]
        elif self.is_train and self.aug_cfg is not None and self.feature_mode != "raw_543":
            rng = self._make_item_rng()
            partner = None
            if label_id is not None:
                peers = self._class_to_indices[label_id]
                if len(peers) > 1:
                    peer_idx = int(rng.choice([p for p in peers if p != idx]))
                    partner = self._load_idx(peer_idx)
            p_norm = apply_augmentations_80(p_norm, self.aug_cfg, rng, partner_same_class=partner)
        return normalized_clip_to_features(
            p_norm, self.feature_mode, scrub_biometrics=self.scrub_biometrics
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        raw_p_norm = self._load_idx(idx)
        row = self.df.iloc[idx]
        lbl_id = int(row["label_id"]) if self.has_labels else None

        feats = self._build_view(raw_p_norm, idx, lbl_id)
        item: dict[str, Any] = {
            "features": torch.from_numpy(feats),
            "length": feats.shape[0],
            "sequence_id": str(row["sequence_id"]),
            "participant_id": str(row["participant_id"]),
        }
        if self.two_view:
            feats2 = self._build_view(raw_p_norm, idx, lbl_id)
            item["features_v2"] = torch.from_numpy(feats2)
            item["length_v2"] = feats2.shape[0]
        if self.has_labels:
            item["label"] = int(row["label_id"])
            item["sign"] = str(row["sign"])
        return item


class NSLContinuousDataset(_BaseLandmarkDataset):
    """Task 1 (Continuous Sign Translation) dataset."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_cfg: DataConfig,
        tokenizer: Any | None = None,
        aug_cfg: AugConfig | None = None,
        is_train: bool = False,
        seed: int = 42,
        cache_in_ram: bool = True,
        shared_store: dict[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__(df, data_cfg, aug_cfg, is_train, seed, cache_in_ram, shared_store)
        self.tokenizer = tokenizer
        self.has_phrases = "phrase" in self.df.columns

    def __getitem__(self, idx: int) -> dict[str, Any]:
        p_norm = self._load_idx(idx)
        row = self.df.iloc[idx]

        if self.is_train and self.aug_cfg is not None and self.feature_mode != "raw_543":
            rng = self._make_item_rng()
            p_norm = apply_augmentations_80(p_norm, self.aug_cfg, rng, partner_same_class=None)

        feats = normalized_clip_to_features(
            p_norm, self.feature_mode, scrub_biometrics=self.scrub_biometrics
        )
        item: dict[str, Any] = {
            "features": torch.from_numpy(feats),
            "length": feats.shape[0],
            "sequence_id": str(row["sequence_id"]),
            "participant_id": str(row["participant_id"]),
        }
        if self.has_phrases:
            phrase = str(row["phrase"])
            item["phrase"] = phrase
            if self.tokenizer is not None:
                item["token_ids"] = torch.tensor(self.tokenizer.encode(phrase, add_bos=True, add_eos=True), dtype=torch.long)
                item["ctc_ids"] = torch.tensor(self.tokenizer.encode(phrase, add_bos=False, add_eos=False), dtype=torch.long)
        return item


def collate_isolated_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Dynamically pad variable-length Track 2 sequences into a batch."""
    B = len(batch)
    max_len = max(b["length"] for b in batch)
    F_dim = batch[0]["features"].shape[-1]

    features = torch.zeros((B, max_len, F_dim), dtype=torch.float32)
    lengths = torch.zeros(B, dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.bool)  # True = valid frame

    for i, b in enumerate(batch):
        T = b["length"]
        features[i, :T] = b["features"]
        lengths[i] = T
        mask[i, :T] = True

    out: dict[str, Any] = {
        "features": features,
        "lengths": lengths,
        "mask": mask,
        "sequence_ids": [b["sequence_id"] for b in batch],
        "participant_ids": [b["participant_id"] for b in batch],
    }
    if "features_v2" in batch[0]:
        max_len2 = max(b["length_v2"] for b in batch)
        features2 = torch.zeros((B, max_len2, F_dim), dtype=torch.float32)
        mask2 = torch.zeros((B, max_len2), dtype=torch.bool)
        for i, b in enumerate(batch):
            T2 = b["length_v2"]
            features2[i, :T2] = b["features_v2"]
            mask2[i, :T2] = True
        out["features_v2"] = features2
        out["mask_v2"] = mask2
    if "label" in batch[0]:
        out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        out["signs"] = [b["sign"] for b in batch]
    return out


def collate_continuous_batch(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    """Dynamically pad variable-length Track 1 sequences and target BPE tokens."""
    out = collate_isolated_batch(batch)
    if "phrase" in batch[0]:
        out["phrases"] = [b["phrase"] for b in batch]
    if "token_ids" in batch[0]:
        B = len(batch)
        max_tgt = max(b["token_ids"].numel() for b in batch)
        tgt_ids = torch.full((B, max_tgt), pad_id, dtype=torch.long)
        tgt_lengths = torch.zeros(B, dtype=torch.long)
        ctc_lengths = torch.zeros(B, dtype=torch.long)
        ctc_concat = []
        for i, b in enumerate(batch):
            n = b["token_ids"].numel()
            tgt_ids[i, :n] = b["token_ids"]
            tgt_lengths[i] = n
            ctc_lengths[i] = b["ctc_ids"].numel()
            ctc_concat.append(b["ctc_ids"])
        out["tgt_ids"] = tgt_ids
        out["tgt_lengths"] = tgt_lengths
        out["ctc_targets"] = torch.cat(ctc_concat, dim=0)
        out["ctc_lengths"] = ctc_lengths
    return out


class NSLContinuousTwoViewDataset(NSLContinuousDataset):
    """Task 1 dataset that also returns a 2nd independently augmented view (for consistency loss)."""

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        if self.is_train and self.aug_cfg is not None and self.feature_mode != "raw_543":
            p2 = apply_augmentations_80(
                self._load_idx(idx), self.aug_cfg, self._make_item_rng(), partner_same_class=None
            )
            f2 = normalized_clip_to_features(
                p2, self.feature_mode, scrub_biometrics=self.scrub_biometrics
            )
            item["features_v2"] = torch.from_numpy(f2)
            item["length_v2"] = f2.shape[0]
        return item
