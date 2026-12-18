"""Generate fixed landmark variants and compare BiLSTM recognition on folds 0 and 1."""
import argparse
import json
from pathlib import Path

import numpy as np

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import load_aida_tables, preload_clip_store
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.training.trainer_track2 import train_track2_cv


ROOT = Path("outputs/finals/offline_bilstm")
CONFIG = Path("outputs/finals/configs/bilstm-track2.yaml")


def variant(clip, rng):
    n = len(clip)
    grid = np.linspace(0, 1, n)
    # Monotonic time map with fixed endpoints, shared by all joints.
    phase = grid + rng.uniform(-0.65, 0.65) * np.sin(2 * np.pi * grid) / (2 * np.pi)
    pos = np.clip(phase * (n - 1), 0, n - 1)
    pos[[0, -1]] = [0, n - 1]
    lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    w = (pos-lo)[:, None, None]
    warped = clip[lo] * (1-w) + clip[hi] * w
    present = np.any(clip[np.rint(pos).astype(int)] != 0, axis=-1)
    # Use the observed pose when one interpolation endpoint is missing.
    missing_lo = ~np.any(clip[lo] != 0, axis=-1)
    missing_hi = ~np.any(clip[hi] != 0, axis=-1)
    warped[missing_lo] = clip[hi][missing_lo]
    warped[missing_hi] = clip[lo][missing_hi]
    angle = np.deg2rad(rng.uniform(-6, 6))
    c, s = np.cos(angle), np.sin(angle)
    # The normalized coordinate origin is the shoulder midpoint.
    warped[..., :2] = warped[..., :2] @ np.array([[c, s], [-s, c]])
    warped[~present] = 0
    return warped.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    _, train, _, _ = load_aida_tables(cfg.data.data_dir)
    splits = make_cv_splits(train, n_folds=cfg.data.n_folds, strategy=cfg.data.split_strategy, seed=cfg.train.seed)
    for fold, (fit, valid) in enumerate(splits[:2]):
        for key in ("sequence_id", "path"):
            assert set(train.iloc[fit][key]).isdisjoint(train.iloc[valid][key])
        print(f"Fold {fold}: {len(fit)} training sources, {len(valid)} untouched validation clips", flush=True)
    if args.plan:
        return
    store = preload_clip_store(train, cfg.data)
    results = {}
    for fold, (fit, valid) in enumerate(splits[:2]):
        folder = ROOT / f"fold{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        sources = train.iloc[fit][["sequence_id", "path", "sign", "participant_id"]].copy()
        sources["array_index"] = range(len(sources))
        sources.to_csv(folder / "sources.csv", index=False)
        train.iloc[valid][["sequence_id","path"]].to_csv(folder / "validation.csv", index=False)
        shape = (len(fit), 4, *store[sources.path.iloc[0]].shape)
        archive = np.lib.format.open_memmap(folder / "variants.npy", mode="w+", dtype="float32", shape=shape)
        rng = np.random.default_rng(cfg.train.seed + fold)
        for i, path in enumerate(sources.path):
            archive[i] = np.stack([variant(store[path], rng) for _ in range(4)])
        archive.flush()
        bank = {path: archive[i] for i, path in enumerate(sources.path)}
        scores = {}
        for arm, views in (("online", None), ("offline", bank)):
            cfg.train.output_dir = str(folder / arm)
            print(f"Training fold {fold} {arm}", flush=True)
            summary = train_track2_cv(cfg, folds_to_run=[fold], shared_store=store, offline_views=views)
            scores[arm] = summary["folds"][0]["best_t2_score"]
        scores["offline_minus_online"] = scores["offline"] - scores["online"]
        results[f"fold{fold}"] = scores
        print(f"Fold {fold}: {scores}", flush=True)
    results["mean_delta"] = float(np.mean([v["offline_minus_online"] for v in results.values()]))
    (ROOT / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
