"""Evaluate a fixed geometric mean of the BiLSTM and Transformer sign probabilities."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.evaluation.submission import _resolve_ckpt_configs
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.metrics import compute_track2_metrics, load_official_metric_module
from aida_nsl.training.trainer_track2 import predict_track2_tta
from finals_motion_match import BASE, DATA, FINALS, OUT, bilstm


@torch.inference_mode()
def predict(paths, query, n):
    lstm = bilstm(paths[0], query, n)
    state = torch.load(paths[1], map_location="cpu", weights_only=False)
    cfg = _resolve_ckpt_configs(state, load_config(FINALS / "configs/transformer-track2.yaml"))
    model = Track2Classifier(FEATURE_DIMS[cfg.data.feature_mode], n, cfg.model)
    missing, extra = model.load_state_dict(state["model_state_dict"], strict=False)
    assert not missing and all(k.startswith("signer_head.") for k in extra)
    transformer, ids, _, _ = predict_track2_tta(model.eval(), query, cfg, torch.device("cpu"), scales=(1.0,))
    assert ids == query.sequence_id.astype(str).tolist()
    return {"bilstm": lstm.argmax(axis=1), "transformer": transformer.argmax(axis=1),
            "ensemble": (np.log(lstm.clip(1e-20)) + np.log(transformer.clip(1e-20))).argmax(axis=1)}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    _, train, test, mapping = load_aida_tables(DATA)
    _, old, former, old_map = load_aida_tables("aida-2026-nsl-semifinal")
    assert mapping == old_map
    labels = {i: sign for sign, i in mapping.items()}
    multishot = make_cv_splits(train, strategy="multishot_cv", n_folds=5, seed=42)
    runs = []
    for f, root in enumerate([FINALS, FINALS / "overnight"]):
        _, val = multishot[f]
        paths = [root / arch / f"track2/fold{f}_best.pt" for arch in ("bilstm", "transformer")]
        runs.append((f"fold{f}", train.iloc[val], paths))
    retro = train[train.sequence_id.isin(former.sequence_id)]
    assert set(old.sequence_id).isdisjoint(retro.sequence_id) and len(retro) == 123
    paths = [Path("outputs") / arch / "track2_full/seed42_final.pt"
             for arch in ("bilstm_track2", "transformer_bn_track2")]
    runs.append(("former_semifinal_test", retro, paths))
    report = {}
    for name, query, paths in runs:
        report[name] = {}
        for method, indices in predict(paths, query, len(mapping)).items():
            words = [labels[i] for i in indices]
            score = compute_track2_metrics(words, query.sign.tolist(), data_dir=DATA)["t2_score"]
            report[name][method] = dict(score=score, correct=int((query.sign == words).sum()), n=len(query))
        print(name, report[name], flush=True)
    (OUT / "ensemble_validation.json").write_text(json.dumps(report, indent=2))
    if not all(r["ensemble"]["score"] > r["bilstm"]["score"] for r in report.values()):
        return
    paths = [FINALS / arch / "track2_full/seed42_final.pt" for arch in ("bilstm", "transformer")]
    mask = test.task_type == "recognition"
    result = predict(paths, test[mask], len(mapping))
    base = pd.read_csv(BASE, keep_default_na=False)
    assert base[["sequence_id", "task_type"]].equals(test[["sequence_id", "task_type"]])
    assert base.loc[mask, "prediction"].tolist() == [labels[i] for i in result["bilstm"]]
    new = base.copy()
    new.loc[mask, "prediction"] = [labels[i] for i in result["ensemble"]]
    load_official_metric_module(DATA)._align(base, new, "sequence_id")
    new.to_csv(OUT / "submission_two_encoders.csv", index=False)


if __name__ == "__main__":
    main()
