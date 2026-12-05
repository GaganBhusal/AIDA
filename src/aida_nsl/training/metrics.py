"""Official AIDA 2026 competition metrics + per-signer Min-Signer auditing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


def load_official_metric_module(data_dir: str | Path = "aida-2026-nsl-semifinal") -> Any:
    """Dynamically load the competition's exact metric.py module."""
    metric_path = Path(data_dir) / "metric.py"
    if not metric_path.exists():
        raise FileNotFoundError(f"Official metric.py not found at {metric_path}")
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("aida_official_metric", metric_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev


def compute_track2_metrics(
    preds: list[str],
    refs: list[str],
    participant_ids: list[str] | None = None,
    data_dir: str | Path = "aida-2026-nsl-semifinal",
) -> dict[str, Any]:
    """Compute official T2 Accuracy, Macro-F1, T2 Score, Precision, Recall, and Min-Signer Score."""
    metric_mod = load_official_metric_module(data_dir)
    acc = metric_mod._accuracy(preds, refs)
    macro_f1 = metric_mod._macro_f1(preds, refs)
    t2_score = metric_mod.T2_ACCURACY_WEIGHT * acc + metric_mod.T2_MACRO_F1_WEIGHT * macro_f1

    prec, rec, _, _ = precision_recall_fscore_support(
        refs, preds, average="macro", zero_division=0
    )

    out: dict[str, Any] = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "precision": float(prec),
        "recall": float(rec),
        "t2_score": float(t2_score),
    }

    if participant_ids is not None:
        per_signer: dict[str, float] = {}
        pids = np.asarray(participant_ids)
        for pid in sorted(set(participant_ids)):
            idx = np.where(pids == pid)[0]
            p_sub = [preds[i] for i in idx]
            r_sub = [refs[i] for i in idx]
            per_signer[str(pid)] = float(metric_mod._accuracy(p_sub, r_sub))
        out["per_signer_accuracy"] = per_signer
        out["min_signer_score"] = min(per_signer.values()) if per_signer else 0.0

    return out


def compute_track1_metrics(
    preds: list[str],
    refs: list[str],
    participant_ids: list[str] | None = None,
    data_dir: str | Path = "aida-2026-nsl-semifinal",
) -> dict[str, Any]:
    """Compute official T1 BLEU-4, ROUGE-L, ChrF++, T1 Score, and Min-Signer ChrF++."""
    metric_mod = load_official_metric_module(data_dir)
    norm_preds = [metric_mod._normalize_text(p) for p in preds]
    norm_refs = [metric_mod._normalize_text(r) for r in refs]

    bleu4 = metric_mod._corpus_bleu4(norm_preds, norm_refs)
    rouge_l = sum(metric_mod._rouge_l(p, r) for p, r in zip(norm_preds, norm_refs)) / len(norm_preds)
    chrf = sum(metric_mod._chrf_plus_plus(p, r) for p, r in zip(norm_preds, norm_refs)) / len(norm_preds)
    t1_score = (
        metric_mod.T1_WEIGHTS["bleu4"] * bleu4
        + metric_mod.T1_WEIGHTS["rouge_l"] * rouge_l
        + metric_mod.T1_WEIGHTS["chrf++"] * chrf
    )

    out: dict[str, Any] = {
        "bleu4": float(bleu4),
        "rouge_l": float(rouge_l),
        "chrf++": float(chrf),
        "t1_score": float(t1_score),
    }

    if participant_ids is not None:
        per_signer: dict[str, float] = {}
        pids = np.asarray(participant_ids)
        for pid in sorted(set(participant_ids)):
            idx = np.where(pids == pid)[0]
            per_signer[str(pid)] = float(
                sum(metric_mod._chrf_plus_plus(norm_preds[i], norm_refs[i]) for i in idx) / len(idx)
            )
        out["per_signer_chrf++"] = per_signer
        out["min_signer_score"] = min(per_signer.values()) if per_signer else 0.0

    return out


def score_official_dataframe(
    solution_df: pd.DataFrame,
    submission_df: pd.DataFrame,
    data_dir: str | Path = "aida-2026-nsl-semifinal",
) -> dict[str, float]:
    """Call metric.py's exact compute_components() for 1:1 Kaggle parity."""
    metric_mod = load_official_metric_module(data_dir)
    return metric_mod.compute_components(solution_df, submission_df, "sequence_id")
