"""Run from the repository root with PYTHONPATH=src and an architecture argument."""
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import NSLIsolatedDataset, collate_isolated_batch, load_aida_tables, preload_clip_store
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.evaluation.submission import _resolve_ckpt_configs
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.metrics import compute_track2_metrics, load_official_metric_module
from aida_nsl.training.trainer_track2 import predict_track2_tta

ROOT = Path("outputs/finals")
OLD_MODELS = {"transformer": "transformer_bn", "squeezeformer": "squeezeformer_nogrl", "bilstm": "bilstm"}
BASE_FILES = {"transformer": "submission_transformer_second", "squeezeformer": "submission_squeezeformer", "bilstm": "submission_bilstm_beam3"}


@torch.inference_mode()
def predict(checkpoint, config, bank, query, signs, scales):
    assert set(bank.sequence_id).isdisjoint(query.sequence_id)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = _resolve_ckpt_configs(state, config)
    model = Track2Classifier(FEATURE_DIMS[cfg.data.feature_mode], len(signs), cfg.model)
    missing, extras = model.load_state_dict(state["model_state_dict"], strict=False)
    assert not missing and all(key.startswith("signer_head.") for key in extras)
    model.eval()
    dataset = NSLIsolatedDataset(bank.reset_index(drop=True), cfg.data, cache_in_ram=False)
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate_isolated_batch)
    centers = torch.zeros_like(model.head.weight)
    for batch in loader:
        embedding = model.encode_pooled(batch["features"], batch["mask"])
        centers.index_add_(0, batch["labels"], F.normalize(embedding))
    assert (centers.norm(dim=1) > 0).all()
    store = preload_clip_store(query, cfg.data)
    outputs = []
    for blend in (False, True):
        if blend:
            model.head.weight.copy_(F.normalize(model.head.weight) + F.normalize(centers))
        probabilities, ids, _, _ = predict_track2_tta(model, query, cfg, torch.device("cpu"), store=store, scales=scales)
        assert ids == query.sequence_id.astype(str).tolist()
        outputs.append([signs[i] for i in probabilities.argmax(axis=1)])
    return outputs


def main(arch):
    cfg = load_config(ROOT / "configs" / f"{arch}-track2.yaml")
    _, train, test, mapping = load_aida_tables(cfg.data.data_dir)
    _, semi_train, semi_test, semi_mapping = load_aida_tables("aida-2026-nsl-semifinal")
    assert mapping == semi_mapping
    retrospective = train[train.sequence_id.isin(semi_test.loc[semi_test.task_type == "recognition", "sequence_id"])]
    assert len(retrospective) == len(train) - len(semi_train) == 123
    signs = {index: label for label, index in mapping.items()}
    fit, valid = make_cv_splits(train, n_folds=cfg.data.n_folds, strategy=cfg.data.split_strategy, seed=cfg.train.seed)[0]
    scales = (1.0,) if arch == "transformer" else (0.85, 1.0, 1.15)
    old_model = OLD_MODELS[arch]
    old_cfg = load_config(f"configs/track2_{old_model}.yaml")
    old_cfg.data.data_dir = cfg.data.data_dir
    runs = [
        ("finals_fold0", ROOT / arch / "track2/fold0_best.pt", cfg, train.iloc[fit], train.iloc[valid]),
        ("former_semifinal_test", Path("outputs") / f"{old_model}_track2/track2_full/seed42_final.pt", old_cfg, semi_train, retrospective),
    ]
    report = {}
    for name, checkpoint, config, bank, query in runs:
        variants = predict(checkpoint, config, bank, query, signs, scales)
        refs = query.sign.tolist()
        report[name] = {"n": len(refs)}
        for method, preds in zip(("baseline", "blended"), variants):
            metrics = compute_track2_metrics(preds, refs, data_dir=cfg.data.data_dir)
            report[name][method] = {"correct": sum(a == b for a, b in zip(refs, preds)), "score": metrics["t2_score"]}
        print(arch, name, report[name], flush=True)
    if all(r["blended"]["score"] > r["baseline"]["score"] for r in report.values()):
        query = test[test.task_type == "recognition"]
        baseline, blended = predict(ROOT / arch / "track2_full/seed42_final.pt", cfg, train, query, signs, scales)
        subs = ROOT / "submissions"
        old = pd.read_csv(subs / (BASE_FILES[arch] + ".csv"), keep_default_na=False)
        key = ["sequence_id", "task_type"]
        assert old[key].equals(test[key]) and old.sequence_id.is_unique
        mask = old.task_type == "recognition"
        assert old.loc[mask, "prediction"].tolist() == baseline, "Production baseline mismatch"
        new = old.copy()
        new.loc[mask, "prediction"] = blended
        assert new.loc[mask, "prediction"].isin(mapping).all()
        assert new.loc[~mask].equals(old.loc[~mask])
        load_official_metric_module(cfg.data.data_dir)._align(old, new, "sequence_id")
        changed = sum(a != b for a, b in zip(baseline, blended))
        report["changed_recognition_rows"] = changed
        if changed:
            new.to_csv(subs / f"submission_{arch}_prototype_blend.csv", index=False)
    (ROOT / "experiments" / f"{arch}_prototype_results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
