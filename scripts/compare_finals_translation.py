"""Test decoder history masking with matched Squeezeformer runs on untouched folds."""
import argparse
import fcntl
import json
from pathlib import Path

import pandas as pd
import torch

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.training.metrics import load_official_metric_module
from aida_nsl.training.trainer_track1 import train_track1_cv, train_track1_full_data
from audit_finals_translation import DATA, ROOT, evaluate, translate

RUN = ROOT / "translation_comparison"
ENCODER = ROOT / "squeezeformer/track2_full/seed42_final.pt"
REFERENCE = ROOT / "motion_match/submission_bilstm_fourth.csv"
ARMS = {"control": 0.0, "masked": 0.18}


def config(arm):
    cfg = load_config(ROOT / "configs/squeezeformer-track1.yaml")
    cfg.model.decoder_history_dropout = ARMS[arm]
    cfg.train.output_dir = str(RUN / arm)
    return cfg


def write_submission(test, words, name):
    base = pd.read_csv(REFERENCE, dtype=str, keep_default_na=False)
    keys = ["sequence_id", "task_type"]
    if not base[keys].equals(test[keys].astype(str)) or not base.sequence_id.is_unique:
        raise ValueError("Unexpected reference IDs")
    mask = base.task_type == "translation"
    sub = base.copy()
    sub.loc[mask, "prediction"] = words
    assert sub.loc[~mask].equals(base.loc[~mask]) and sub.prediction.str.strip().ne("").all()
    load_official_metric_module(DATA)._align(base, sub, "sequence_id")
    dest = RUN / f"submission_{name}_translation.csv"
    tmp = dest.with_suffix(".tmp")
    sub.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(sub)
    tmp.replace(dest)
    print(f"Validated {dest}, {int((sub.prediction != base.prediction).sum())} translations changed")


def existing_candidate(test):
    source = pd.read_csv(ROOT / "submissions/submission_squeezeformer.csv", keep_default_na=False)
    keys = ["sequence_id", "task_type"]
    assert source[keys].equals(test[keys])
    write_submission(test, source.loc[source.task_type == "translation", "prediction"].tolist(), "squeezeformer")


def compare(train, test):
    cfg = config("control")
    splits = make_cv_splits(train, n_folds=cfg.data.n_folds, strategy=cfg.data.split_strategy,
                            seed=cfg.train.seed)
    results = {}
    for fold in (2, 3):
        fit, valid = splits[fold]
        assert set(train.iloc[fit].path).isdisjoint(train.iloc[valid].path)
        frame = train.iloc[valid].reset_index(drop=True)
        results[fold] = {}
        for arm in ARMS:
            cfg = config(arm)
            checkpoint = RUN / arm / cfg.name / "track1" / f"fold{fold}_last.pt"
            marker = checkpoint.with_suffix(".done")
            if not (marker.exists() and checkpoint.exists()):
                print(f"Training {arm} on fold {fold}", flush=True)
                train_track1_cv(cfg, folds_to_run=[fold], pretrained_encoder_ckpt=ENCODER, export_last=True)
                marker.touch()
            words = translate(checkpoint, frame)
            results[fold][arm] = evaluate(words, frame.phrase.tolist())
            print(f"Fold {fold} {arm}", results[fold][arm], flush=True)
            (RUN / "comparison.json").write_text(json.dumps(results, indent=2))
    if not all(row["masked"]["t1_score"] > row["control"]["t1_score"] for row in results.values()):
        print("Masking did not win both folds. Retaining the original Squeezeformer candidate.")
        return
    path, = train_track1_full_data(config("masked"), seeds=[42], pretrained_encoder_ckpt=ENCODER)
    words = translate(path, test[test.task_type == "translation"].reset_index(drop=True))
    write_submission(test, words, "masked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    RUN.mkdir(exist_ok=True, parents=True)
    with (RUN / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        train, _, test, _ = load_aida_tables(DATA)
        existing_candidate(test)
        state = torch.load(ENCODER, map_location="cpu", weights_only=False)
        assert state["config"]["model"]["backbone"] == config("masked").model.backbone
        if not args.prepare_only:
            compare(train, test)


if __name__ == "__main__":
    main()
