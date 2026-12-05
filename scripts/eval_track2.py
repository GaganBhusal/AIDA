"""Evaluate Task 2 CV fold checkpoints on unseen validation clips (Top-1/Top-5, Macro-F1, T2 Score, Cross-Signer)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import (
    NSLIsolatedDataset,
    collate_isolated_batch,
    load_aida_tables,
)
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.metrics import compute_track2_metrics
from aida_nsl.training.trainer_track2 import predict_track2_loader, predict_track2_tta


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Task 2 CV checkpoint(s) on held-out validation clips.")
    parser.add_argument("--config", default="configs/track2_isolated.yaml")
    parser.add_argument("--folds", type=int, nargs="*", default=[0], help="Which CV folds to evaluate.")
    parser.add_argument("--ckpt-dir", default=None, help="Directory with fold{i}_best.pt checkpoints.")
    parser.add_argument("--show-samples", type=int, default=10, help="Number of sample predictions to print.")
    parser.add_argument("--tta", action="store_true", help="Enable 3-scale temporal TTA.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, train_t2, _, sign_map = load_aida_tables(cfg.data.data_dir)
    idx_to_sign = {v: k for k, v in sign_map.items()}
    in_dim = FEATURE_DIMS[cfg.data.feature_mode]

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else Path(cfg.train.output_dir) / cfg.name / "track2"
    splits = make_cv_splits(
        train_t2,
        n_folds=cfg.data.n_folds,
        strategy=cfg.data.split_strategy,
        seed=cfg.train.seed,
    )

    all_probs: list[np.ndarray] = []
    all_refs: list[str] = []
    all_pids: list[str] = []
    all_cross_mask: list[bool] = []

    for fold_idx in args.folds:
        ckpt_path = ckpt_dir / f"fold{fold_idx}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}. Run: python scripts/train_track2.py --config {args.config} --folds {fold_idx}"
            )
        tr_idx, va_idx = splits[fold_idx]
        tr_df = train_t2.iloc[tr_idx].reset_index(drop=True)
        va_df = train_t2.iloc[va_idx].reset_index(drop=True)

        tr_sign_signers: dict[str, set[str]] = {}
        for s_name, pid in zip(tr_df["sign"].tolist(), tr_df["participant_id"].astype(str).tolist()):
            tr_sign_signers.setdefault(str(s_name), set()).add(pid)

        for s_name, pid in zip(va_df["sign"].tolist(), va_df["participant_id"].astype(str).tolist()):
            seen = tr_sign_signers.get(str(s_name), set())
            all_cross_mask.append(bool(seen and str(pid) not in seen))

        model = Track2Classifier(in_dim=in_dim, num_classes=len(sign_map), cfg=cfg.model).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state_dict"], strict=False)

        if args.tta:
            probs, _, pids, refs = predict_track2_tta(model, va_df, cfg, device)
        else:
            va_ds = NSLIsolatedDataset(va_df, cfg.data, aug_cfg=None, is_train=False)
            va_loader = DataLoader(va_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate_isolated_batch)
            probs, _, pids, refs = predict_track2_loader(model, va_loader, device)
        all_probs.append(probs)
        all_refs.extend(refs)
        all_pids.extend(pids)

    probs_cat = np.concatenate(all_probs, axis=0)
    top1_ids = probs_cat.argmax(axis=-1)
    top5_ids = np.argsort(-probs_cat, axis=-1)[:, :5]
    preds = [idx_to_sign[int(i)] for i in top1_ids]
    ref_ids = [sign_map[r] for r in all_refs]
    top5_acc = float(np.mean([ref_ids[i] in top5_ids[i] for i in range(len(ref_ids))]))

    metrics = compute_track2_metrics(preds, all_refs, all_pids, data_dir=cfg.data.data_dir)
    metrics["top5_accuracy"] = top5_acc
    metrics["val_samples"] = len(all_refs)

    cross_idx = [i for i, is_c in enumerate(all_cross_mask) if is_c]
    if cross_idx:
        metrics["cross_signer_accuracy"] = float(
            np.mean([preds[i] == all_refs[i] for i in cross_idx])
        )
        metrics["cross_signer_samples"] = len(cross_idx)

    print("=== Track 2 Unseen-Clip Validation Results ===")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, ensure_ascii=False, indent=2))

    if args.show_samples > 0:
        print(f"\n=== Sample Predictions (first {min(args.show_samples, len(preds))}) ===")
        for i in range(min(args.show_samples, len(preds))):
            ok = "OK" if preds[i] == all_refs[i] else "MISS"
            conf = float(probs_cat[i, top1_ids[i]])
            print(f"  [{ok:4s}] signer={all_pids[i]} | true='{all_refs[i]}' | pred='{preds[i]}' ({conf*100:.1f}%)")


if __name__ == "__main__":
    main()
