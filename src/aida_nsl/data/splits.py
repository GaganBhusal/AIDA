"""Cross-validation splitters: multishot_cv (1-shot aware), GroupKFold (signer-disjoint), and KFold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold


def make_cv_splits(
    df: pd.DataFrame,
    n_folds: int = 5,
    strategy: str = "multishot_cv",
    group_col: str = "participant_id",
    label_col: str = "label_id",
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate train/val index pairs.

    Strategies:
        - 'multishot_cv': Keeps all 1-shot classes in train across every fold (preventing
          impossible 0-shot validation classes in 1,498-way NSL recognition) and splits
          all >=2-shot classes stratified across folds so every val class has >=1 train shot.
          Falls back cleanly to 'group_kfold' if no class has >=2 samples (e.g. tiny smoke slices)
          or if label_col is absent (e.g. Track 1).
        - 'group_kfold': Strict GroupKFold partitioned by participant_id (zero signer overlap).
        - 'kfold': Standard shuffled KFold.
    """
    n_samples = len(df)

    if strategy == "multishot_cv" and label_col in df.columns:
        labels = df[label_col].to_numpy()
        vals, counts = np.unique(labels, return_counts=True)
        multi_classes = set(vals[counts >= 2].tolist())
        if len(multi_classes) >= 2:
            is_multi = np.isin(labels, list(multi_classes))
            single_idx = np.where(~is_multi)[0]
            multi_idx = np.where(is_multi)[0]
            multi_labels = labels[multi_idx]

            min_class_count = int(counts[counts >= 2].min())
            # StratifiedKFold works cleanly up to min_class_count; if n_folds > min_class_count (e.g. 5 > 2),
            # sort by label and assign round-robin so every class with >=2 samples puts at least 1 in train!
            effective_folds = min(n_folds, len(multi_idx))
            if effective_folds >= 2:
                rng = np.random.default_rng(seed)
                splits: list[tuple[np.ndarray, np.ndarray]] = []
                # Group indices by class, shuffle within each class, and deal at most (len - 1) items to val folds
                val_buckets: list[list[int]] = [[] for _ in range(effective_folds)]
                cls_groups: dict[int, list[int]] = {}
                for idx_val, lbl in zip(multi_idx.tolist(), multi_labels.tolist()):
                    cls_groups.setdefault(int(lbl), []).append(idx_val)

                cursor = 0
                for lbl in sorted(cls_groups.keys()):
                    members = cls_groups[lbl]
                    rng.shuffle(members)
                    # Hold out each member into a distinct fold so the remaining >=1 members stay in train
                    for m in members:
                        val_buckets[cursor % effective_folds].append(m)
                        cursor += 1

                all_idx = np.arange(n_samples, dtype=np.int64)
                for f in range(effective_folds):
                    va = np.array(sorted(val_buckets[f]), dtype=np.int64)
                    if va.size == 0:
                        continue
                    va_mask = np.zeros(n_samples, dtype=bool)
                    va_mask[va] = True
                    # Single-shot classes are never in val_buckets, so they always remain in tr
                    tr = all_idx[~va_mask]
                    splits.append((tr, va))
                if splits:
                    return splits
        # Fallback when label_col has no multi-shot classes (e.g. small unit-test slice)
        strategy = "group_kfold" if group_col in df.columns else "kfold"

    if strategy == "group_kfold":
        groups = df[group_col].astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        effective_folds = min(n_folds, n_groups)
        if effective_folds < 2:
            raise ValueError(f"Need at least 2 unique {group_col} values for GroupKFold, got {n_groups}")
        splitter = GroupKFold(n_splits=effective_folds)
        splits = list(splitter.split(np.zeros(n_samples), groups=groups))
        verify_no_signer_leakage(df, splits, group_col=group_col)
        return splits

    if strategy == "kfold":
        splitter = KFold(n_splits=min(n_folds, n_samples), shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(n_samples)))

    if strategy == "stratified_kfold" and label_col in df.columns:
        labels = df[label_col].to_numpy()
        splitter = StratifiedKFold(n_splits=min(n_folds, n_samples), shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(n_samples), labels))

    raise ValueError(f"Unknown or inapplicable split strategy: {strategy}")


def verify_no_signer_leakage(
    df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    group_col: str = "participant_id",
) -> None:
    """Assert zero signer overlap between train and validation indices in every fold."""
    groups = df[group_col].astype(str).to_numpy()
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_signers = set(groups[tr_idx])
        va_signers = set(groups[va_idx])
        overlap = tr_signers & va_signers
        if overlap:
            raise AssertionError(
                f"Signer leakage detected in fold {fold_idx}: {sorted(overlap)}"
            )
