"""Track 2 Training Engine: 1-shot-aware CV, EMA, Cross-Signer Audit & Full-Data Multi-Seed."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from aida_nsl.config import ExperimentConfig, seed_everything
from aida_nsl.data.aida_dataset import (
    NSLIsolatedDataset,
    collate_isolated_batch,
    load_aida_tables,
    normalized_clip_to_features,
    preload_clip_store,
)
from aida_nsl.data.augmentations import resample_sequence
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.awp import AWP
from aida_nsl.training.losses import Track2Loss
from aida_nsl.training.metrics import compute_track2_metrics


class _ModelEMA:
    """Lightweight Exponential Moving Average of model weights & buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ema_p, src_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(d).add_(src_p.data, alpha=1.0 - d)
        for ema_b, src_b in zip(self.ema.buffers(), model.buffers()):
            ema_b.data.copy_(src_b.data)


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def predict_track2_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    model.eval()
    all_probs: list[np.ndarray] = []
    seq_ids: list[str] = []
    pids: list[str] = []
    signs: list[str] = []
    for batch in loader:
        x = batch["features"].to(device)
        mask = batch["mask"].to(device)
        logits = model(x, mask)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
        seq_ids.extend(batch["sequence_ids"])
        pids.extend(batch["participant_ids"])
        if "signs" in batch:
            signs.extend(batch["signs"])
    return np.concatenate(all_probs, axis=0), seq_ids, pids, signs


@torch.no_grad()
def predict_track2_tta(
    model: nn.Module,
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    device: torch.device,
    store: dict[str, np.ndarray] | None = None,
    scales: tuple[float, ...] = (0.85, 1.0, 1.15),
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """3-scale temporal Test-Time Augmentation averaging across speed perturbations."""
    model.eval()
    clip_store = store if store is not None else preload_clip_store(df, cfg.data)
    probs_sum: np.ndarray | None = None
    seq_ids = df["sequence_id"].astype(str).tolist()
    pids = df["participant_id"].astype(str).tolist()
    signs = df["sign"].astype(str).tolist() if "sign" in df.columns else []

    for sc in scales:
        batch_feats: list[torch.Tensor] = []
        batch_lens: list[int] = []
        for rel_path in df["path"].astype(str).tolist():
            p_norm = clip_store[rel_path]
            if abs(sc - 1.0) > 1e-4:
                tgt_t = max(16, int(round(p_norm.shape[0] * sc)))
                p_norm = resample_sequence(p_norm, tgt_t)
            feat = normalized_clip_to_features(
                p_norm,
                cfg.data.feature_mode,  # type: ignore[arg-type]
                scrub_biometrics=cfg.data.scrub_signer_biometrics,
            )
            batch_feats.append(torch.from_numpy(feat))
            batch_lens.append(feat.shape[0])

        sc_probs: list[np.ndarray] = []
        bs = cfg.train.batch_size
        for i in range(0, len(batch_feats), bs):
            chunk = batch_feats[i : i + bs]
            lens = batch_lens[i : i + bs]
            max_t = max(lens)
            x = torch.zeros((len(chunk), max_t, chunk[0].shape[-1]), dtype=torch.float32, device=device)
            mask = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
            for j, (f_t, l_t) in enumerate(zip(chunk, lens)):
                x[j, :l_t] = f_t.to(device)
                mask[j, :l_t] = True
            probs = torch.softmax(model(x, mask).float(), dim=-1).cpu().numpy()
            sc_probs.append(probs)
        sc_cat = np.concatenate(sc_probs, axis=0)
        probs_sum = sc_cat if probs_sum is None else (probs_sum + sc_cat)

    assert probs_sum is not None
    return probs_sum / float(len(scales)), seq_ids, pids, signs


def train_track2_cv(
    cfg: ExperimentConfig,
    df_override: pd.DataFrame | None = None,
    folds_to_run: list[int] | None = None,
    shared_store: dict[str, np.ndarray] | None = None,
    offline_views: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run N-fold Track 2 CV training and save checkpoints, OOF predictions, and summary JSON."""
    seed_everything(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.train.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    _, train_t2, _, sign_map = load_aida_tables(cfg.data.data_dir)
    df = df_override.reset_index(drop=True) if df_override is not None else train_t2
    idx_to_sign = {v: k for k, v in sign_map.items()}
    num_classes = len(sign_map)
    in_dim = FEATURE_DIMS[cfg.data.feature_mode]

    store = shared_store if shared_store is not None else preload_clip_store(df, cfg.data)
    print(f"[Track 2 CV] Device={device} | Clips={len(df)} | Classes={num_classes} | Strategy={cfg.data.split_strategy}", flush=True)

    out_dir = Path(cfg.train.output_dir) / cfg.name / "track2"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = make_cv_splits(
        df,
        n_folds=cfg.data.n_folds,
        strategy=cfg.data.split_strategy,
        seed=cfg.train.seed,
    )

    oof_probs = np.zeros((len(df), num_classes), dtype=np.float32)
    oof_covered = np.zeros(len(df), dtype=bool)
    oof_is_cross_signer = np.zeros(len(df), dtype=bool)
    fold_summaries: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        if folds_to_run is not None and fold_idx not in folds_to_run:
            continue

        tr_df = df.iloc[tr_idx].reset_index(drop=True)
        va_df = df.iloc[va_idx].reset_index(drop=True)

        tr_sign_signers: dict[str, set[str]] = {}
        for s_name, pid in zip(tr_df["sign"].tolist(), tr_df["participant_id"].astype(str).tolist()):
            tr_sign_signers.setdefault(str(s_name), set()).add(pid)
        for orig_i in va_idx:
            s_name = str(df.iloc[orig_i]["sign"])
            pid = str(df.iloc[orig_i]["participant_id"])
            seen_signers = tr_sign_signers.get(s_name, set())
            if seen_signers and (pid not in seen_signers):
                oof_is_cross_signer[orig_i] = True

        use_two_view = float(cfg.model.consistency_weight) > 0.0 and cfg.aug.enabled
        tr_ds = NSLIsolatedDataset(
            tr_df,
            cfg.data,
            cfg.aug,
            is_train=True,
            seed=cfg.train.seed + fold_idx,
            shared_store=store,
            two_view=use_two_view,
            offline_views=offline_views,
        )
        va_ds = NSLIsolatedDataset(
            va_df, cfg.data, None, is_train=False, seed=cfg.train.seed + fold_idx, shared_store=store
        )

        tr_loader = DataLoader(
            tr_ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            collate_fn=collate_isolated_batch,
        )
        va_loader = DataLoader(
            va_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            collate_fn=collate_isolated_batch,
        )

        tr_signers = sorted(tr_df["participant_id"].astype(str).unique().tolist())
        signer_to_idx = {s: i for i, s in enumerate(tr_signers)}
        adv_w = float(cfg.model.signer_adv_weight)
        num_signers = len(tr_signers) if adv_w > 0.0 else 0

        model = Track2Classifier(
            in_dim=in_dim, num_classes=num_classes, cfg=cfg.model, num_signers=num_signers
        ).to(device)
        ema_helper = _ModelEMA(model, decay=cfg.train.ema_decay) if cfg.train.ema_decay > 0.0 else None
        criterion = Track2Loss(label_smoothing=cfg.model.label_smoothing)
        signer_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        scheduler = _build_cosine_warmup_scheduler(
            optimizer, cfg.train.epochs, cfg.train.warmup_epochs
        )
        awp = AWP(model, adv_lr=cfg.train.awp_lr, adv_eps=cfg.train.awp_eps)

        epoch_scores: list[float] = []
        best_score = -1.0
        best_probs: np.ndarray | None = None
        best_metrics: dict[str, Any] = {}
        ckpt_path = out_dir / f"fold{fold_idx}_best.pt"

        for epoch in range(1, cfg.train.epochs + 1):
            model.train()
            grl_lambda = min(1.0, float(epoch) / float(max(1, min(25, cfg.train.epochs))))
            for batch in tr_loader:
                x = batch["features"].to(device)
                mask = batch["mask"].to(device)
                y = batch["labels"].to(device)
                s_y = (
                    torch.tensor(
                        [signer_to_idx[str(pid)] for pid in batch["participant_ids"]],
                        dtype=torch.long,
                        device=device,
                    )
                    if num_signers > 1
                    else None
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, s_logits, emb1 = model.forward_with_signer(
                        x, mask, grl_lambda=grl_lambda, return_embedding=True
                    )
                    loss = criterion(logits, y)
                    if "features_v2" in batch and float(cfg.model.consistency_weight) > 0.0:
                        x2 = batch["features_v2"].to(device)
                        m2 = batch["mask_v2"].to(device)
                        logits2, _, emb2 = model.forward_with_signer(
                            x2, m2, grl_lambda=grl_lambda, return_embedding=True
                        )
                        loss = 0.5 * (loss + criterion(logits2, y))
                        cos_sim = F.cosine_similarity(
                            F.normalize(emb1.float(), dim=-1),
                            F.normalize(emb2.float(), dim=-1),
                            dim=-1,
                        )
                        loss = loss + float(cfg.model.consistency_weight) * (1.0 - cos_sim).mean()
                    if s_logits is not None and s_y is not None:
                        loss = loss + adv_w * signer_criterion(s_logits, s_y)
                loss.backward()

                if cfg.train.awp_enabled and epoch >= cfg.train.awp_start_epoch:
                    awp.attack_step()
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        adv_logits = model(x, mask)
                        adv_loss = criterion(adv_logits, y)
                    optimizer.zero_grad(set_to_none=True)
                    adv_loss.backward()
                    awp.restore()

                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()
                if ema_helper is not None:
                    ema_helper.update(model)

            scheduler.step()

            eval_model = ema_helper.ema if (ema_helper is not None and epoch >= cfg.train.warmup_epochs) else model
            probs, _, pids, refs = predict_track2_loader(eval_model, va_loader, device)
            pred_ids = probs.argmax(axis=-1)
            preds = [idx_to_sign[int(i)] for i in pred_ids]
            metrics = compute_track2_metrics(preds, refs, pids, data_dir=cfg.data.data_dir)

            epoch_scores.append(float(metrics["t2_score"]))
            if metrics["t2_score"] > best_score:
                best_score = metrics["t2_score"]
                best_probs = probs
                best_metrics = metrics
                torch.save(
                    {
                        "model_state_dict": eval_model.state_dict(),
                        "epoch": epoch,
                        "metrics": metrics,
                        "config": cfg.to_dict(),
                    },
                    ckpt_path,
                )

            if epoch == 1 or epoch % 10 == 0 or epoch == cfg.train.epochs:
                print(
                    f"  [T2 Fold {fold_idx}] Ep {epoch:03d}/{cfg.train.epochs} | "
                    f"val_acc={metrics['accuracy']:.4f} val_f1={metrics['macro_f1']:.4f} "
                    f"t2_score={metrics['t2_score']:.4f} (best={best_score:.4f})",
                    flush=True,
                )

        assert best_probs is not None
        oof_probs[va_idx] = best_probs
        oof_covered[va_idx] = True
        fold_summaries.append(
            {"fold": fold_idx, "best_t2_score": best_score, "epoch_scores": epoch_scores, "metrics": best_metrics}
        )

    cov_idx = np.where(oof_covered)[0]
    oof_pred_ids = oof_probs[cov_idx].argmax(axis=-1)
    oof_preds = [idx_to_sign[int(i)] for i in oof_pred_ids]
    oof_refs = df.iloc[cov_idx]["sign"].tolist()
    oof_pids = df.iloc[cov_idx]["participant_id"].tolist()
    oof_metrics = compute_track2_metrics(oof_preds, oof_refs, oof_pids, data_dir=cfg.data.data_dir)

    cross_idx = np.where(oof_covered & oof_is_cross_signer)[0]
    if cross_idx.size > 0:
        cross_preds = [idx_to_sign[int(i)] for i in oof_probs[cross_idx].argmax(axis=-1)]
        cross_refs = df.iloc[cross_idx]["sign"].tolist()
        oof_metrics["cross_signer_accuracy"] = float(
            sum(p == r for p, r in zip(cross_preds, cross_refs)) / len(cross_refs)
        )
        oof_metrics["cross_signer_count"] = int(cross_idx.size)

    summary = {
        "experiment": cfg.name,
        "backbone": cfg.model.backbone,
        "feature_mode": cfg.data.feature_mode,
        "split_strategy": cfg.data.split_strategy,
        "oof_metrics": oof_metrics,
        "folds": fold_summaries,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def train_track2_full_data(
    cfg: ExperimentConfig,
    seeds: list[int] | None = None,
    df_override: pd.DataFrame | None = None,
    stop_epoch: int | None = None,
) -> list[Path]:
    """Train on 100% of Track 2 data across multiple seeds with EMA."""
    last_epoch = cfg.train.epochs if stop_epoch is None else stop_epoch
    if not 1 <= last_epoch <= cfg.train.epochs:
        raise ValueError("stop_epoch must be within the configured schedule")
    run_seeds = seeds if seeds is not None else [cfg.train.seed, cfg.train.seed + 100, cfg.train.seed + 200]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.train.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    _, train_t2, _, sign_map = load_aida_tables(cfg.data.data_dir)
    df = df_override.reset_index(drop=True) if df_override is not None else train_t2
    num_classes = len(sign_map)
    in_dim = FEATURE_DIMS[cfg.data.feature_mode]
    store = preload_clip_store(df, cfg.data)

    out_dir = Path(cfg.train.output_dir) / cfg.name / "track2_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_ckpts: list[Path] = []

    all_signers = sorted(df["participant_id"].astype(str).unique().tolist())
    signer_to_idx = {s: i for i, s in enumerate(all_signers)}
    adv_w = float(cfg.model.signer_adv_weight)
    num_signers = len(all_signers) if adv_w > 0.0 else 0

    use_two_view = float(cfg.model.consistency_weight) > 0.0 and cfg.aug.enabled
    for s in run_seeds:
        print(f"[Track 2 Full-Data] Training seed={s} on all {len(df)} clips (export epoch {last_epoch}, schedule {cfg.train.epochs})...", flush=True)
        seed_everything(s)
        ds = NSLIsolatedDataset(
            df, cfg.data, cfg.aug, is_train=True, seed=s, shared_store=store, two_view=use_two_view
        )
        loader = DataLoader(
            ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            collate_fn=collate_isolated_batch,
        )
        model = Track2Classifier(
            in_dim=in_dim, num_classes=num_classes, cfg=cfg.model, num_signers=num_signers
        ).to(device)
        ema_helper = _ModelEMA(model, decay=cfg.train.ema_decay) if cfg.train.ema_decay > 0.0 else None
        criterion = Track2Loss(label_smoothing=cfg.model.label_smoothing)
        signer_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        scheduler = _build_cosine_warmup_scheduler(optimizer, cfg.train.epochs, cfg.train.warmup_epochs)
        awp = AWP(model, adv_lr=cfg.train.awp_lr, adv_eps=cfg.train.awp_eps)

        for epoch in range(1, last_epoch + 1):
            model.train()
            grl_lambda = min(1.0, float(epoch) / float(max(1, min(25, cfg.train.epochs))))
            for batch in loader:
                x = batch["features"].to(device)
                mask = batch["mask"].to(device)
                y = batch["labels"].to(device)
                s_y = (
                    torch.tensor(
                        [signer_to_idx[str(pid)] for pid in batch["participant_ids"]],
                        dtype=torch.long,
                        device=device,
                    )
                    if num_signers > 1
                    else None
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, s_logits, emb1 = model.forward_with_signer(
                        x, mask, grl_lambda=grl_lambda, return_embedding=True
                    )
                    loss = criterion(logits, y)
                    if "features_v2" in batch and float(cfg.model.consistency_weight) > 0.0:
                        x2 = batch["features_v2"].to(device)
                        m2 = batch["mask_v2"].to(device)
                        logits2, _, emb2 = model.forward_with_signer(
                            x2, m2, grl_lambda=grl_lambda, return_embedding=True
                        )
                        loss = 0.5 * (loss + criterion(logits2, y))
                        cos_sim = F.cosine_similarity(
                            F.normalize(emb1.float(), dim=-1),
                            F.normalize(emb2.float(), dim=-1),
                            dim=-1,
                        )
                        loss = loss + float(cfg.model.consistency_weight) * (1.0 - cos_sim).mean()
                    if s_logits is not None and s_y is not None:
                        loss = loss + adv_w * signer_criterion(s_logits, s_y)
                loss.backward()

                if cfg.train.awp_enabled and epoch >= cfg.train.awp_start_epoch:
                    awp.attack_step()
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        adv_loss = criterion(model(x, mask), y)
                    optimizer.zero_grad(set_to_none=True)
                    adv_loss.backward()
                    awp.restore()

                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()
                if ema_helper is not None:
                    ema_helper.update(model)
            scheduler.step()
            if epoch == 1 or epoch % 10 == 0 or epoch == last_epoch:
                print(f"  [T2 Seed {s}] Ep {epoch:03d}/{cfg.train.epochs} | last_loss={float(loss.detach().cpu()):.4f}", flush=True)

        export_model = ema_helper.ema if ema_helper is not None and (stop_epoch is None or last_epoch >= cfg.train.warmup_epochs) else model
        ckpt_path = out_dir / f"seed{s}_final.pt"
        torch.save({"model_state_dict": export_model.state_dict(), "epoch": last_epoch, "seed": s, "config": cfg.to_dict()}, ckpt_path)
        saved_ckpts.append(ckpt_path)

    return saved_ckpts
