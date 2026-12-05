"""Automated 3-Phase Ablation Suite matching Proposal Section 3.2 (with shared RAM caches)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aida_nsl.config import DataConfig, ExperimentConfig
from aida_nsl.data.aida_dataset import load_aida_tables, preload_clip_store
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.evaluation.export_benchmark import (
    benchmark_onnx_cpu_latency,
    count_parameters,
    export_track2_to_onnx,
)
from aida_nsl.models.baselines import StaticRFBaseline
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.metrics import compute_track2_metrics
from aida_nsl.training.trainer_track1 import train_track1_cv
from aida_nsl.training.trainer_track2 import train_track2_cv


def _run_static_rf_phase1(
    cfg: ExperimentConfig,
    df: pd.DataFrame,
    sign_map: dict[str, int],
    folds_to_run: list[int] | None,
    store_80: dict[str, np.ndarray],
) -> dict[str, Any]:
    idx_to_sign = {v: k for k, v in sign_map.items()}
    splits = make_cv_splits(df, n_folds=cfg.data.n_folds, strategy=cfg.data.split_strategy, seed=cfg.train.seed)

    seqs = [store_80[str(p)].reshape(-1, 240) for p in df["path"]]
    labels = df["label_id"].to_numpy()
    oof_preds: list[str] = []
    oof_refs: list[str] = []
    oof_pids: list[str] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        if folds_to_run is not None and fold_idx not in folds_to_run:
            continue
        rf = StaticRFBaseline(n_estimators=150, seed=cfg.train.seed + fold_idx)
        rf.fit([seqs[i] for i in tr_idx], labels[tr_idx])
        pred_ids = rf.predict([seqs[i] for i in va_idx])
        oof_preds.extend(idx_to_sign[int(p)] for p in pred_ids)
        oof_refs.extend(df.iloc[va_idx]["sign"].tolist())
        oof_pids.extend(df.iloc[va_idx]["participant_id"].tolist())

    return compute_track2_metrics(oof_preds, oof_refs, oof_pids, data_dir=cfg.data.data_dir)


def run_ablation_suite(
    base_cfg: ExperimentConfig,
    fast_mode: bool = False,
    df_t2_override: pd.DataFrame | None = None,
    df_t1_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run Phase 1 (Features), Phase 2 (Backbones+Latency), and Phase 3 (Regularization+CTC)."""
    train_t1, train_t2, _, sign_map = load_aida_tables(base_cfg.data.data_dir)

    df_t2 = df_t2_override.reset_index(drop=True) if df_t2_override is not None else train_t2
    df_t1 = df_t1_override.reset_index(drop=True) if df_t1_override is not None else train_t1
    folds = [0] if fast_mode else None

    # Preload 80-pt & 543-pt stores once so all 3 ablation phases reuse RAM
    cfg_t2_80 = DataConfig(
        data_dir=base_cfg.data.data_dir,
        feature_mode="kinematic_80",
        max_seq_len=base_cfg.data.max_seq_len,
        canonical_len=base_cfg.data.canonical_len,
        canonicalize_chirality=base_cfg.data.canonicalize_chirality,
    )
    cfg_t1_80 = DataConfig(
        data_dir=base_cfg.data.data_dir,
        feature_mode="kinematic_80",
        max_seq_len=base_cfg.data.max_seq_len,
        canonical_len=0,
        canonicalize_chirality=base_cfg.data.canonicalize_chirality,
    )
    cfg_543 = DataConfig(
        data_dir=base_cfg.data.data_dir,
        feature_mode="raw_543",
        max_seq_len=base_cfg.data.max_seq_len,
        canonical_len=base_cfg.data.canonical_len,
    )
    store_t2_80 = preload_clip_store(df_t2, cfg_t2_80)
    store_t2_543 = preload_clip_store(df_t2, cfg_543)
    store_t1_80 = preload_clip_store(df_t1, cfg_t1_80)

    results: dict[str, Any] = {"phase1_features": [], "phase2_backbones": [], "phase3_regularization": []}

    # --- Phase 1: Baseline vs. Kinematic Subset ---
    rf_metrics = _run_static_rf_phase1(base_cfg, df_t2, sign_map, folds, store_t2_80)
    results["phase1_features"].append({"variant": "StaticRF (42-hand)", **rf_metrics})

    for mode in ("raw_543", "coords_80", "kinematic_80"):
        c = copy.deepcopy(base_cfg)
        c.name = f"ablation_p1_{mode}"
        c.data.feature_mode = mode
        if fast_mode:
            c.train.epochs = 2
        s = store_t2_543 if mode == "raw_543" else store_t2_80
        res = train_track2_cv(c, df_override=df_t2, folds_to_run=folds, shared_store=s)
        results["phase1_features"].append({"variant": mode, **res["oof_metrics"]})

    # --- Phase 2: Backbone Ablation + ONNX CPU Latency ---
    for backbone in ("bilstm", "transformer", "squeezeformer"):
        c = copy.deepcopy(base_cfg)
        c.name = f"ablation_p2_{backbone}"
        c.model.backbone = backbone
        if fast_mode:
            c.train.epochs = 2
        res = train_track2_cv(c, df_override=df_t2, folds_to_run=folds, shared_store=store_t2_80)

        in_dim = FEATURE_DIMS[c.data.feature_mode]
        model = Track2Classifier(in_dim=in_dim, num_classes=len(sign_map), cfg=c.model)
        n_params = count_parameters(model)
        onnx_path = Path(c.train.output_dir) / c.name / f"{backbone}.onnx"
        export_track2_to_onnx(model, in_dim=in_dim, out_path=onnx_path, seq_len=64)
        bench = benchmark_onnx_cpu_latency(onnx_path, in_dim=in_dim, seq_len=64, warmup=3, n_runs=15)

        results["phase2_backbones"].append(
            {
                "backbone": backbone,
                "params": n_params,
                "ms_per_frame": bench["ms_per_frame"],
                "fps": bench["fps"],
                "meets_25ms_target": bench["meets_25ms_target"],
                **res["oof_metrics"],
            }
        )

    # --- Phase 3: Regularization & CTC Alignment ---
    p3_variants = [
        ("full_reg_ctc", True, True, 0.3),
        ("no_finger_drop", False, True, 0.3),
        ("no_awp", True, False, 0.3),
        ("no_aux_ctc", True, True, 0.0),
    ]
    for vname, use_fdrop, use_awp, lam_ctc in p3_variants:
        c = copy.deepcopy(base_cfg)
        c.name = f"ablation_p3_{vname}"
        c.task = "track1"
        c.data.canonical_len = 0
        c.data.split_strategy = "group_kfold"
        c.aug.finger_dropout_prob = base_cfg.aug.finger_dropout_prob if use_fdrop else 0.0
        c.train.awp_enabled = use_awp
        c.model.lambda_ctc = lam_ctc
        if fast_mode:
            c.train.epochs = 2
        res = train_track1_cv(c, df_override=df_t1, folds_to_run=folds, shared_store=store_t1_80)
        results["phase3_regularization"].append({"variant": vname, **res["oof_metrics"]})

    out_file = Path(base_cfg.train.output_dir) / "ablation_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results
