"""Compare time-aligned landmark exemplars and BiLSTM recognition on labeled holdouts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
from scipy.spatial.distance import cdist

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import load_aida_tables, load_normalized_clip
from aida_nsl.data.augmentations import resample_sequence
from aida_nsl.data.preprocessing import FEATURE_DIMS, mirror_landmarks_80
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.evaluation.submission import _resolve_ckpt_configs
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.metrics import compute_track2_metrics, load_official_metric_module
from aida_nsl.training.trainer_track2 import predict_track2_tta


FINALS = Path("outputs/finals")
DATA = FINALS / "data/final-public"
OUT = FINALS / "motion_match"
BASE = FINALS / "submissions/submission_bilstm_beam3.csv"
FRAMES = 16
PARENTS = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]


def describe(path):
    clip = load_normalized_clip(DATA / path, canonical_len=48)
    clip = median_filter(clip, size=(3, 1, 1), mode="nearest")
    # Canonicalize the active hand using presence, elevation and motion.
    activity = []
    for wrist in (0, 21):
        pts = clip[:, wrist]
        present = (pts != 0).any(-1)
        motion = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        raised = np.clip(0.65 - pts[:, 1], 0, 1.5)
        activity.append((raised * present).mean() + 3 * np.median(motion))
    if activity[0] > activity[1]:
        clip = mirror_landmarks_80(clip)
    clip = resample_sequence(clip, FRAMES)
    pieces = []
    for start, importance in [(21, 1.0), (0, 0.5)]:
        hand = clip[:, start:start + 21]
        valid = np.any(hand[:, 0] != 0, axis=-1)
        wrist = hand[:, :1]
        palm_size = np.linalg.norm(hand[:, 9, :2] - wrist[:, 0, :2], axis=-1)
        scale = max(np.median(palm_size[valid]) if valid.any() else 0., 0.05)
        relative = (hand - wrist) / scale
        relative[..., 2] *= 0.55
        bones = relative - relative[:, PARENTS]
        unit = bones / np.maximum(np.linalg.norm(bones, axis=-1, keepdims=True), 0.07)
        # Normalize component widths so the numerous finger coordinates do not drown out location.
        def add(values, weight):
            flat = values.reshape(FRAMES, -1)
            pieces.append(np.clip(flat, -3, 3) * np.sqrt(importance * weight / flat.shape[1]))
        add(relative[:, 1:], 1.0)
        add(unit[:, 1:], 0.8)
        add(wrist[:, 0, :2], 1.6)
        add(wrist[:, 0, :2] - wrist[:, 0, :2].mean(axis=0), 1.7)
        add(valid.astype(float)[:, None], 0.5)
    left, right = clip[:, 0, :2], clip[:, 21, :2]
    both = (left != 0).any(axis=1) & (right != 0).any(axis=1)
    pieces.append(np.clip((left-right) * both[:, None], -2, 2) * 0.5)
    return np.ascontiguousarray(np.concatenate(pieces, axis=1), dtype=np.float32)


def template_distances(bank, query):
    # A coarse five-bin search, then band-limited dynamic time warping for the closest exemplars.
    def coarse(clips):
        return np.concatenate([p.mean(axis=1) for p in np.array_split(clips, 5, axis=1)], axis=1)
    coarse_dist = cdist(coarse(query), coarse(bank), "sqeuclidean") / 5
    output = np.full(coarse_dist.shape, np.inf)
    for i, example in enumerate(query):
        count = min(80, len(bank))
        idx = np.argpartition(coarse_dist[i], count - 1)[:count]
        selected = bank[idx]
        cost = cdist(selected.reshape(-1, example.shape[1]), example, "sqeuclidean").reshape(count, FRAMES, FRAMES)
        dp = np.full((count, FRAMES + 1, FRAMES + 1), np.inf)
        dp[:, 0, 0] = 0
        for t in range(1, FRAMES + 1):
            for u in range(max(1, t-4), min(FRAMES, t+4)+1):
                local = cost[:, t-1, u-1]
                dp[:, t, u] = np.minimum(dp[:, t-1, u-1] + 2*local,
                                          np.minimum(dp[:, t-1, u], dp[:, t, u-1]) + local)
        output[i, idx] = 0.8 * dp[:, -1, -1] / (2 * FRAMES) + 0.2 * coarse_dist[i, idx]
    return output


@torch.inference_mode()
def bilstm(ckpt, frame, classes):
    cfg = load_config(FINALS / "configs/bilstm-track2.yaml")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = _resolve_ckpt_configs(state, cfg)
    model = Track2Classifier(FEATURE_DIMS[cfg.data.feature_mode], classes, cfg.model)
    missing, extras = model.load_state_dict(state["model_state_dict"], strict=False)
    assert not missing and all(k.startswith("signer_head.") for k in extras)
    probs, ids, _, _ = predict_track2_tta(model.eval(), frame, cfg, torch.device("cpu"))
    assert ids == frame.sequence_id.astype(str).tolist()
    return probs


def predictions(bank, query, descriptors, ckpt, n_classes):
    assert set(bank.sequence_id).isdisjoint(query.sequence_id)
    feats = lambda frame: np.stack([descriptors[p] for p in frame.path])
    distance = template_distances(feats(bank), feats(query))
    best = np.full((len(query), n_classes), np.inf)
    for j, label in enumerate(bank.label_id):
        best[:, label] = np.minimum(best[:, label], distance[:, j])
    probs = bilstm(ckpt, query, n_classes)
    # Combine confidence gaps on a comparable per-query scale. Rank 10 gives a local scale.
    def relative(cost):
        gap = np.partition(cost, 9, axis=1)[:, 9:10] - cost.min(axis=1, keepdims=True)
        return (cost-cost.min(axis=1, keepdims=True)) / np.maximum(gap, 1e-8)
    neural = relative(-np.log(probs.clip(1e-20)))
    motion = relative(best)
    return {"bilstm": probs.argmax(axis=1), "motion": best.argmin(axis=1),
            "fused": (neural + motion).argmin(axis=1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, train, test, mapping = load_aida_tables(DATA)
    _, old, former_test, old_mapping = load_aida_tables("aida-2026-nsl-semifinal")
    assert mapping == old_mapping
    retro = train[train.sequence_id.isin(former_test.sequence_id)]
    assert len(retro) == 123 and len(old) + len(retro) == len(train)
    query_test = test[test.task_type == "recognition"]
    all_paths = pd.concat([train.path, query_test.path]).unique()
    descriptors = {p: describe(p) for p in all_paths}
    labels = {i:t for t,i in mapping.items()}
    final_model = FINALS / "bilstm/track2_full/seed42_final.pt"
    folds = make_cv_splits(train, strategy="multishot_cv", n_folds=5, seed=42)
    report = {}
    splits = []
    for f, root in [(0, FINALS), (1, FINALS / "overnight")]:
        fit, valid = folds[f]
        splits.append((f"fold{f}", train.iloc[fit], train.iloc[valid], root / f"bilstm/track2/fold{f}_best.pt"))
    splits.append(("former_semifinal_test", old, retro, Path("outputs/bilstm_track2/track2_full/seed42_final.pt")))
    for name, fit, valid, model in splits:
        preds = predictions(fit, valid, descriptors, model, len(mapping))
        report[name] = {}
        for method, indices in preds.items():
            text = [labels[i] for i in indices]
            stats = compute_track2_metrics(text, valid.sign.tolist(), data_dir=DATA)
            report[name][method] = dict(score=stats["t2_score"], correct=int((text == valid.sign).sum()), n=len(valid))
        print(name, report[name], flush=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2))
    # Choose on the two development folds, require improvement on the retrospective check.
    choice = max(("bilstm","motion","fused"), key=lambda m: sum(report[f][m]["score"] for f in ("fold0","fold1")))
    if choice == "bilstm" or report["former_semifinal_test"][choice]["score"] <= report["former_semifinal_test"]["bilstm"]["score"]:
        print("Candidate did not pass both comparisons", flush=True)
        return
    preds = predictions(train, query_test, descriptors, final_model, len(mapping))
    base = pd.read_csv(BASE, keep_default_na=False)
    keys = ["sequence_id","task_type"]
    assert test[keys].equals(base[keys]) and base.sequence_id.is_unique
    mask = base.task_type == "recognition"
    original = [labels[i] for i in preds["bilstm"]]
    assert original == base.loc[mask, "prediction"].tolist()
    updated = base.copy()
    updated.loc[mask, "prediction"] = [labels[i] for i in preds[choice]]
    assert updated.loc[~mask].equals(base.loc[~mask]) and updated.loc[mask,"prediction"].isin(mapping).all()
    load_official_metric_module(DATA)._align(base, updated, "sequence_id")
    changed = int((base.prediction != updated.prediction).sum())
    path = OUT / f"submission_bilstm_{choice}.csv"
    updated.to_csv(path, index=False)
    print("Selected", choice, "changed", changed, "saved", path, flush=True)


if __name__ == "__main__":
    main()
