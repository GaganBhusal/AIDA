"""Generate and validate Kaggle submission.csv with multi-checkpoint ensembles for T2 & T1."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aida_nsl.config import ExperimentConfig, ModelConfig
from aida_nsl.data.aida_dataset import (
    NSLContinuousDataset,
    NSLIsolatedDataset,
    collate_continuous_batch,
    collate_isolated_batch,
    load_aida_tables,
)
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.metrics import load_official_metric_module
from aida_nsl.training.trainer_track1 import predict_track1_loader
from aida_nsl.training.trainer_track2 import predict_track2_tta


def _mbr_consensus_select(candidates: list[str], metric_mod: Any) -> str:
    """Minimum Bayes Risk selection maximizing expected ChrF++ + ROUGE-L across ensemble hypotheses."""
    clean = [c.strip() for c in candidates if c and c.strip()]
    if not clean:
        return "अ"
    if len(set(clean)) == 1:
        return clean[0]

    best_hyp = clean[0]
    best_utility = -1.0
    for hyp in clean:
        util = 0.0
        for ref in clean:
            util += 0.5 * metric_mod._chrf_plus_plus(hyp, ref) + 0.5 * metric_mod._rouge_l(hyp, ref)
        if util > best_utility:
            best_utility = util
            best_hyp = hyp
    return best_hyp


def generate_kaggle_submission(
    cfg_t2: ExperimentConfig,
    cfg_t1: ExperimentConfig,
    t2_ckpts: list[str | Path],
    t1_ckpt: str | Path | None = None,
    t1_ckpts: list[str | Path] | None = None,
    out_csv: str | Path = "outputs/submission.csv",
    beam_size: int = 3,
    t2_weights: list[float] | None = None,
) -> pd.DataFrame:
    """Run ensemble inference for T2 (prob avg) and T1 (MBR consensus), then validate format."""
    resolved_t1_ckpts: list[str | Path] = []
    if t1_ckpts:
        resolved_t1_ckpts.extend(t1_ckpts)
    elif t1_ckpt is not None:
        resolved_t1_ckpts.append(t1_ckpt)
    if not resolved_t1_ckpts:
        raise ValueError("Provide at least one Track 1 checkpoint via t1_ckpts or t1_ckpt.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_df, sign_map = load_aida_tables(cfg_t2.data.data_dir)
    idx_to_sign = {v: k for k, v in sign_map.items()}
    metric_mod = load_official_metric_module(cfg_t2.data.data_dir)

    t2_test = test_df[test_df["task_type"] == "recognition"].reset_index(drop=True)
    t1_test = test_df[test_df["task_type"] == "translation"].reset_index(drop=True)

    pred_map: dict[str, str] = {}

    # Track 2 (multi-fold / multi-seed ensemble + 3-scale temporal TTA)
    if len(t2_test) > 0:
        in_dim_t2 = FEATURE_DIMS[cfg_t2.data.feature_mode]
        probs_sum = np.zeros((len(t2_test), len(sign_map)), dtype=np.float32)

        weights = t2_weights if t2_weights else [1.0] * len(t2_ckpts)
        assert len(weights) == len(t2_ckpts), "t2_weights must match t2_ckpts length"
        valid_keys = {f.name for f in fields(ModelConfig)}
        for ckpt, w in zip(t2_ckpts, weights):
            state = torch.load(ckpt, map_location=device)
            saved_model_cfg = state.get("config", {}).get("model", {})
            m_cfg = ModelConfig(**{k: v for k, v in saved_model_cfg.items() if k in valid_keys}) if saved_model_cfg else cfg_t2.model
            model = Track2Classifier(in_dim=in_dim_t2, num_classes=len(sign_map), cfg=m_cfg).to(device)
            model.load_state_dict(state["model_state_dict"], strict=False)
            probs, _, _, _ = predict_track2_tta(model, t2_test, cfg_t2, device)
            probs_sum += float(w) * probs

        avg_ids = (probs_sum / max(1e-8, float(sum(weights)))).argmax(axis=-1)
        for sid, cid in zip(t2_test["sequence_id"].astype(str).tolist(), avg_ids):
            pred_map[sid] = idx_to_sign[int(cid)]

    # Track 1 (single or multi-checkpoint Minimum Bayes Risk ensemble)
    if len(t1_test) > 0:
        in_dim_t1 = FEATURE_DIMS[cfg_t1.data.feature_mode]
        per_sid_hyps: dict[str, list[str]] = {str(s): [] for s in t1_test["sequence_id"].tolist()}

        for ckpt in resolved_t1_ckpts:
            state_t1 = torch.load(ckpt, map_location=device)
            tok = DevanagariBPETokenizer(state_t1["tokenizer_model"])
            t1_ds = NSLContinuousDataset(t1_test, cfg_t1.data, tokenizer=tok, aug_cfg=None, is_train=False)
            t1_loader = DataLoader(
                t1_ds, batch_size=cfg_t1.train.batch_size, shuffle=False, collate_fn=collate_continuous_batch
            )
            model_t1 = Track1Translator(
                in_dim=in_dim_t1, vocab_size=tok.vocab_size, cfg=cfg_t1.model, pad_id=tok.PAD_ID
            ).to(device)
            model_t1.load_state_dict(state_t1["model_state_dict"], strict=False)
            preds, _, _, sids = predict_track1_loader(
                model_t1, t1_loader, tok, device, max_len=cfg_t1.model.max_decode_len, beam_size=beam_size
            )
            for sid, txt in zip(sids, preds):
                per_sid_hyps[str(sid)].append(txt)

        for sid, hyps in per_sid_hyps.items():
            pred_map[sid] = _mbr_consensus_select(hyps, metric_mod)

    sub = pd.DataFrame(
        {
            "sequence_id": test_df["sequence_id"],
            "task_type": test_df["task_type"],
            "prediction": test_df["sequence_id"].astype(str).map(pred_map),
        }
    )

    dummy_truth = sub.assign(
        prediction=sub["task_type"].map({"recognition": idx_to_sign[0], "translation": "नमस्ते"})
    )
    _ = metric_mod._align(dummy_truth, sub, "sequence_id")

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False, encoding="utf-8")
    return sub
