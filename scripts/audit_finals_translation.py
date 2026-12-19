"""Compare the actual translation recipes with fixed folds and a shuffled-clip control."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aida_nsl.config import load_config
from aida_nsl.data.aida_dataset import NSLContinuousDataset, collate_continuous_batch, load_aida_tables
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from aida_nsl.evaluation.submission import _mbr_consensus_select, _predict_t1_joint_tta, _resolve_ckpt_configs
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.training.metrics import compute_track1_metrics, load_official_metric_module
from aida_nsl.training.trainer_track1 import predict_track1_loader

ROOT = Path("outputs/finals")
DATA = ROOT / "data/final-public"
OUT = ROOT / "translation_audit"
ARCHS = ("squeezeformer", "transformer", "quartznet", "region_stgcn", "bilstm")


@torch.inference_mode()
def translate(path, frame, beam=1):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = _resolve_ckpt_configs(state, load_config(ROOT / "configs/bilstm-track1.yaml"))
    cfg.train.batch_size = state["config"]["train"]["batch_size"]
    tok = DevanagariBPETokenizer(state["tokenizer_model"])
    net = Track1Translator(FEATURE_DIMS[cfg.data.feature_mode], tok.vocab_size, cfg.model, tok.PAD_ID)
    missing, extra = net.load_state_dict(state["model_state_dict"], strict=False)
    assert not missing and all(k.startswith("signer_head.") for k in extra)
    device = torch.device("cpu")
    ds = NSLContinuousDataset(frame, cfg.data, tok, is_train=False)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, collate_fn=collate_continuous_batch)
    primary, _, _, ids = predict_track1_loader(net.eval(), loader, tok, device,
                                              max_len=cfg.model.max_decode_len, beam_size=beam)
    assert ids == frame.sequence_id.astype(str).tolist()
    joint = _predict_t1_joint_tta([net], frame, cfg, tok, device)
    metric = load_official_metric_module(DATA)
    return [_mbr_consensus_select([p] + joint[sid] * 2, metric) for p, sid in zip(primary, ids)]


def evaluate(preds, refs):
    metrics = compute_track1_metrics(preds, refs, data_dir=DATA)
    metric = load_official_metric_module(DATA)
    # Every prediction paired with every incorrect reference once, for a chance comparison.
    pairs = [(p, r) for i, p in enumerate(preds) for j, r in enumerate(refs) if i != j]
    control = np.mean([metric._rouge_l(p, r) + metric._chrf_plus_plus(p, r) for p, r in pairs])
    metrics["paired_minus_shuffled_overlap"] = (metrics["rouge_l"] + metrics["chrf++"] - control) / 2
    metrics["unique"] = len(set(preds))
    metrics["n"] = len(refs)
    return metrics


def main():
    OUT.mkdir(exist_ok=True)
    train, _, _, _ = load_aida_tables(DATA)
    folds = make_cv_splits(train, n_folds=5, strategy="kfold", seed=42)
    report = {}
    for arch in ARCHS:
        report[arch] = {}
        for fold, (fit, valid) in enumerate(folds[:2]):
            root = ROOT if fold == 0 and arch in ARCHS[:2] + ("bilstm",) else ROOT / "overnight"
            path = root / arch / f"track1/fold{fold}_best.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            cfg = state["config"]
            assert cfg["model"]["backbone"] == arch and cfg["train"]["seed"] == 42
            assert cfg["data"]["split_strategy"] == "kfold" and cfg["data"]["n_folds"] == 5
            assert set(train.iloc[fit].sequence_id).isdisjoint(train.iloc[valid].sequence_id)
            frame = train.iloc[valid].reset_index(drop=True)
            preds = translate(path, frame, 3 if arch == "bilstm" else 1)
            stats = evaluate(preds, frame.phrase.tolist())
            report[arch][str(fold)] = stats
            print(arch, fold, stats, flush=True)
            (OUT / "scores.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
