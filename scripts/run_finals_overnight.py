"""Validate checkpoint timing, train both tasks and create one local CSV per architecture."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import traceback

import pandas as pd
import torch

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.evaluation.submission import generate_kaggle_submission
from aida_nsl.training.trainer_track1 import train_track1_cv, train_track1_full_data
from aida_nsl.training.trainer_track2 import train_track2_cv, train_track2_full_data


FINALS = Path("outputs/finals")
RUN = FINALS / "overnight"
ORIGINAL = ("bilstm", "transformer", "squeezeformer")
MODELS = (*ORIGINAL, "quartznet", "region_stgcn")


def config(arch, task):
    directory = FINALS / "configs" if arch in ORIGINAL else Path("configs/finals")
    return load_config(directory / f"{arch}-track{task}.yaml", {"train": {"output_dir": str(RUN)}})


def full_checkpoint(root, arch, task):
    return root / arch / f"track{task}_full" / "seed42_final.pt"


def fold_scores(cfg, task, fold, encoder):
    # A best checkpoint may already exist for a run interrupted mid-fold.
    # Only the score history written after the last epoch establishes completion.
    directory = RUN / cfg.name / f"track{task}"
    record = directory / f"fold{fold}_scores.json"
    best = directory / f"fold{fold}_best.pt"
    if record.is_file() and best.is_file():
        scores = json.loads(record.read_text())
        if len(scores) == cfg.train.epochs:
            return scores
    print(f"Validating {cfg.name} Track {task}, fold {fold}", flush=True)
    if task == 1:
        summary = train_track1_cv(cfg, folds_to_run=[fold], pretrained_encoder_ckpt=encoder)
    else:
        summary = train_track2_cv(cfg, folds_to_run=[fold])
    scores = summary["folds"][0]["epoch_scores"]
    assert len(scores) == cfg.train.epochs and best.is_file()
    write_json(record, scores)
    return scores


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def choose_epoch(arch, task, encoder=None):
    cfg = config(arch, task)
    if arch in ORIGINAL:
        source = FINALS / arch / f"track{task}/fold0_best.pt"
        candidate = int(torch.load(source, map_location="cpu", weights_only=False)["epoch"])
    else:
        first = fold_scores(cfg, task, 0, encoder)
        candidate = 1 + max(range(len(first)), key=first.__getitem__)
    second = fold_scores(cfg, task, 1, encoder)
    # Fold 0 nominates the candidate. Fold 1 compares it to the normal end of training.
    early, final = second[candidate - 1], second[-1]
    selected = candidate if early > final else cfg.train.epochs
    decision = dict(fold0_epoch=candidate, fold1_candidate_score=early,
                    fold1_final_score=final, selected_epoch=selected, schedule_epochs=cfg.train.epochs)
    write_json(RUN / arch / f"track{task}" / "selection.json", decision)
    print(f"{arch} Track {task}: {decision}", flush=True)
    return selected


def fit_full(arch, task, epoch, encoder=None):
    cfg = config(arch, task)
    checkpoint = full_checkpoint(RUN, arch, task)
    marker = checkpoint.with_suffix(".complete.json")
    recipe = {"epoch": epoch, "encoder": str(encoder) if encoder else None}
    if checkpoint.exists() and marker.exists() and json.loads(marker.read_text()) == recipe:
        return checkpoint
    if task == 2 and arch in ORIGINAL and epoch == cfg.train.epochs:
        # The existing full recognition model already used the same seed and schedule.
        return full_checkpoint(FINALS, arch, task)
    if task == 1:
        paths = train_track1_full_data(cfg, seeds=[42], pretrained_encoder_ckpt=encoder, stop_epoch=epoch)
    else:
        paths = train_track2_full_data(cfg, seeds=[42], stop_epoch=epoch)
    assert paths == [checkpoint] and checkpoint.is_file()
    write_json(marker, recipe)
    return checkpoint


def run_model(arch, test, vocabulary):
    # The original Track 1 comparison uses the same full recognition initialization as fold 0.
    if arch in ORIGINAL:
        t1_epoch = choose_epoch(arch, 1, full_checkpoint(FINALS, arch, 2))
    t2_epoch = choose_epoch(arch, 2)
    recognition = fit_full(arch, 2, t2_epoch)
    if arch not in ORIGINAL:
        t1_epoch = choose_epoch(arch, 1, recognition)
    translation = fit_full(arch, 1, t1_epoch, recognition)
    path = RUN / "submissions" / f"submission_{arch}.csv"
    tmp = path.with_suffix(".tmp")
    generate_kaggle_submission(
        config(arch, 2), config(arch, 1), [recognition], t1_ckpt=translation,
        out_csv=tmp, beam_size=3 if arch == "bilstm" else 1,
        t1_joint=arch != "bilstm",
        t2_tta_scales=(1.0,) if arch == "transformer" else (0.85, 1.0, 1.15),
    )
    result = pd.read_csv(tmp, keep_default_na=False)
    keys = ["sequence_id", "task_type"]
    if not result[keys].equals(test[keys]) or not result.sequence_id.is_unique:
        raise ValueError(f"{arch}: submission IDs or task order differ from test.csv")
    if not result.prediction.str.strip().ne("").all():
        raise ValueError(f"{arch}: empty prediction")
    if not result.loc[result.task_type == "recognition", "prediction"].isin(vocabulary).all():
        raise ValueError(f"{arch}: unknown recognition label")
    tmp.replace(path)
    print(f"Saved {len(result)} validated rows to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Check inputs and display stages without training.")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    _, _, test, vocabulary = load_aida_tables(config("bilstm", 1).data.data_dir)
    for arch in MODELS:
        for task in (1, 2):
            cfg = config(arch, task)
            assert cfg.name == cfg.model.backbone == arch and cfg.task == f"track{task}"
            if arch in ORIGINAL:
                for path in [FINALS / arch / f"track{task}/fold0_best.pt", full_checkpoint(FINALS, arch, 2)]:
                    if not path.is_file():
                        raise FileNotFoundError(path)
        print(f"{arch}: " + ("T1 fold 1, T2 fold 1, full T2 → full T1"
                             if arch in ORIGINAL else "T2 folds 0/1 → full T2 → T1 folds 0/1 → full T1")
              + " → submission", flush=True)
    if args.plan:
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An overnight run is already active.")
        failed = []
        for arch in MODELS:
            try:
                run_model(arch, test, vocabulary)
            except Exception:
                traceback.print_exc()
                failed.append(arch)
        if failed:
            raise SystemExit(f"Failed architectures: {', '.join(failed)}. See the log and rerun to resume.")
        print(f"Finished all five architectures. CSVs: {RUN / 'submissions'}", flush=True)


if __name__ == "__main__":
    main()
