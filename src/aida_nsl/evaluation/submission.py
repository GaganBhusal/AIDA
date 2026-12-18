"""Generate and validate Kaggle submission.csv with multi-checkpoint ensembles for T2 & T1."""

from __future__ import annotations

import copy
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aida_nsl.config import DataConfig, ExperimentConfig, ModelConfig
from aida_nsl.data.aida_dataset import (
    NSLContinuousDataset,
    collate_continuous_batch,
    load_aida_tables,
    normalized_clip_to_features,
    preload_clip_store,
)
from aida_nsl.data.augmentations import resample_sequence
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.metrics import load_official_metric_module
from aida_nsl.training.trainer_track1 import predict_track1_loader
from aida_nsl.training.trainer_track2 import predict_track2_tta


def _resolve_ckpt_configs(
    state: dict[str, Any], base_cfg: ExperimentConfig
) -> ExperimentConfig:
    """Resolve per-checkpoint ModelConfig and DataConfig cleanly from checkpoint metadata."""
    resolved = copy.deepcopy(base_cfg)
    saved_cfg = state.get("config", {})
    if not isinstance(saved_cfg, dict):
        return resolved

    saved_model = saved_cfg.get("model", {})
    if isinstance(saved_model, dict) and saved_model:
        valid_m = {f.name for f in fields(ModelConfig)}
        merged_m = {**resolved.model.__dict__, **{k: v for k, v in saved_model.items() if k in valid_m}}
        resolved.model = ModelConfig(**merged_m)

    saved_data = saved_cfg.get("data", {})
    if isinstance(saved_data, dict) and saved_data:
        valid_d = {f.name for f in fields(DataConfig)}
        # Keep caller's data_dir/num_workers, inherit preprocessing/normalization fields from checkpoint
        keep = {"data_dir", "num_workers"}
        merged_d = {
            **resolved.data.__dict__,
            **{k: v for k, v in saved_data.items() if k in valid_d and k not in keep},
        }
        resolved.data = DataConfig(**merged_d)
    return resolved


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


@torch.no_grad()
def _predict_t1_joint_tta(
    models: list[Track1Translator],
    test_df: pd.DataFrame,
    cfg: ExperimentConfig,
    tok: DevanagariBPETokenizer,
    device: torch.device,
    scales: tuple[float, ...] = (0.9, 1.0, 1.1),
) -> dict[str, list[str]]:
    """Run step-by-step joint log-prob ensemble greedy decoding across temporal TTA scales."""
    store = preload_clip_store(test_df, cfg.data)
    sids = test_df["sequence_id"].astype(str).tolist()
    out: dict[str, list[str]] = {sid: [] for sid in sids}
    bs = max(1, cfg.train.batch_size)
    max_len = cfg.model.max_decode_len

    for sc in scales:
        feats: list[torch.Tensor] = []
        for rel_path in test_df["path"].astype(str).tolist():
            pn = store[rel_path]
            if abs(sc - 1.0) > 1e-4:
                pn = resample_sequence(pn, max(16, int(round(pn.shape[0] * sc))))
            feats.append(
                torch.from_numpy(
                    normalized_clip_to_features(
                        pn,
                        cfg.data.feature_mode,  # type: ignore[arg-type]
                        scrub_biometrics=cfg.data.scrub_signer_biometrics,
                    )
                )
            )
        for i in range(0, len(feats), bs):
            chunk = feats[i : i + bs]
            max_t = max(f.shape[0] for f in chunk)
            x = torch.zeros((len(chunk), max_t, chunk[0].shape[-1]), dtype=torch.float32, device=device)
            mask = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
            for j, f in enumerate(chunk):
                x[j, : f.shape[0]] = f.to(device)
                mask[j, : f.shape[0]] = True
            seqs = Track1Translator.joint_ensemble_decode(
                models, x, mask, bos_id=tok.BOS_ID, eos_id=tok.EOS_ID, max_len=max_len
            )
            for sid, seq in zip(sids[i : i + bs], seqs):
                txt = tok.decode(seq)
                out[sid].append(txt if txt else "अ")
    return out


def generate_kaggle_submission(
    cfg_t2: ExperimentConfig,
    cfg_t1: ExperimentConfig,
    t2_ckpts: list[str | Path],
    t1_ckpt: str | Path | None = None,
    t1_ckpts: list[str | Path] | None = None,
    out_csv: str | Path = "outputs/submission.csv",
    beam_size: int = 1,
    t2_weights: list[float] | None = None,
    t1_joint: bool = True,
    t1_tta_scales: tuple[float, ...] = (0.9, 1.0, 1.1),
    t2_tta_scales: tuple[float, ...] = (0.85, 1.0, 1.15),
) -> pd.DataFrame:
    """Run ensemble inference for T2 (weighted prob avg) and T1 (joint decoding + MBR consensus)."""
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

    # Track 2 (multi-arch / multi-resolution ensemble + 3-scale temporal TTA)
    if len(t2_test) > 0:
        probs_sum = np.zeros((len(t2_test), len(sign_map)), dtype=np.float32)
        weights = t2_weights if t2_weights else [1.0] * len(t2_ckpts)
        assert len(weights) == len(t2_ckpts), "t2_weights must match t2_ckpts length"

        t2_store_cache: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
        for ckpt, w in zip(t2_ckpts, weights):
            state = torch.load(ckpt, map_location=device)
            ck_cfg = _resolve_ckpt_configs(state, cfg_t2)
            in_dim_t2 = FEATURE_DIMS[ck_cfg.data.feature_mode]
            store_key = (ck_cfg.data.feature_mode, ck_cfg.data.canonical_len, ck_cfg.data.max_seq_len)
            if store_key not in t2_store_cache:
                t2_store_cache[store_key] = preload_clip_store(t2_test, ck_cfg.data)

            model = Track2Classifier(in_dim=in_dim_t2, num_classes=len(sign_map), cfg=ck_cfg.model).to(device)
            model.load_state_dict(state["model_state_dict"], strict=False)
            probs, _, _, _ = predict_track2_tta(
                model, t2_test, ck_cfg, device, store=t2_store_cache[store_key], scales=t2_tta_scales
            )
            probs_sum += float(w) * probs

        avg_ids = (probs_sum / max(1e-8, float(sum(weights)))).argmax(axis=-1)
        for sid, cid in zip(t2_test["sequence_id"].astype(str).tolist(), avg_ids):
            pred_map[sid] = idx_to_sign[int(cid)]

    # Track 1 (per-checkpoint decode + shared-vocab joint log-prob ensemble + TTA + MBR consensus)
    if len(t1_test) > 0:
        per_sid_hyps: dict[str, list[str]] = {str(s): [] for s in t1_test["sequence_id"].tolist()}
        vocab_groups: dict[tuple[Any, ...], list[tuple[Track1Translator, ExperimentConfig, DevanagariBPETokenizer]]] = {}

        for ckpt in resolved_t1_ckpts:
            state_t1 = torch.load(ckpt, map_location=device)
            ck_cfg = _resolve_ckpt_configs(state_t1, cfg_t1)
            tok = DevanagariBPETokenizer(state_t1["tokenizer_model"])
            in_dim_t1 = FEATURE_DIMS[ck_cfg.data.feature_mode]

            t1_ds = NSLContinuousDataset(t1_test, ck_cfg.data, tokenizer=tok, aug_cfg=None, is_train=False)
            t1_loader = DataLoader(
                t1_ds, batch_size=ck_cfg.train.batch_size, shuffle=False, collate_fn=collate_continuous_batch
            )
            model_t1 = Track1Translator(
                in_dim=in_dim_t1, vocab_size=tok.vocab_size, cfg=ck_cfg.model, pad_id=tok.PAD_ID
            ).to(device)
            model_t1.load_state_dict(state_t1["model_state_dict"], strict=False)
            preds, _, _, sids = predict_track1_loader(
                model_t1, t1_loader, tok, device, max_len=ck_cfg.model.max_decode_len, beam_size=beam_size
            )
            for sid, txt in zip(sids, preds):
                per_sid_hyps[str(sid)].append(txt)

            tok_key = (
                str(Path(state_t1["tokenizer_model"]).resolve()),
                ck_cfg.data.feature_mode,
                ck_cfg.data.canonical_len,
                ck_cfg.data.max_seq_len,
                ck_cfg.data.scrub_signer_biometrics,
            )
            vocab_groups.setdefault(tok_key, []).append((model_t1, ck_cfg, tok))

        if t1_joint:
            for entries in vocab_groups.values():
                if len(entries) < 2 and len(t1_tta_scales) <= 1:
                    continue
                grp_models = [e[0] for e in entries]
                rep_cfg = entries[0][1]
                rep_tok = entries[0][2]
                joint_map = _predict_t1_joint_tta(
                    grp_models, t1_test, rep_cfg, rep_tok, device, scales=t1_tta_scales
                )
                for sid, txts in joint_map.items():
                    # Weight joint ensemble consensus candidates in MBR pool
                    per_sid_hyps[sid].extend(txts)
                    per_sid_hyps[sid].extend(txts)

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
