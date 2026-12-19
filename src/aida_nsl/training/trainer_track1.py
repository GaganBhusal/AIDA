"""Track 1 (Continuous Translation) training: CV + full-data multi-seed, with 2-view consistency & GRL."""

from __future__ import annotations

import json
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
    NSLContinuousDataset,
    NSLContinuousTwoViewDataset,
    collate_continuous_batch,
    load_aida_tables,
    preload_clip_store,
)
from aida_nsl.data.preprocessing import FEATURE_DIMS
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.training.awp import AWP
from aida_nsl.training.losses import Track1JointLoss
from aida_nsl.training.metrics import compute_track1_metrics
from aida_nsl.training.trainer_track2 import _ModelEMA, _build_cosine_warmup_scheduler


@torch.no_grad()
def predict_track1_loader(
    model: nn.Module,
    loader: DataLoader,
    tokenizer: DevanagariBPETokenizer,
    device: torch.device,
    max_len: int = 48,
    beam_size: int = 1,
) -> tuple[list[str], list[str], list[str], list[str]]:
    model.eval()
    preds: list[str] = []
    refs: list[str] = []
    pids: list[str] = []
    seq_ids: list[str] = []
    for batch in loader:
        x = batch["features"].to(device)
        mask = batch["mask"].to(device)
        if beam_size > 1:
            token_seqs = model.beam_search_decode(
                x, mask, bos_id=tokenizer.BOS_ID, eos_id=tokenizer.EOS_ID, max_len=max_len, beam_size=beam_size
            )
        else:
            token_seqs = model.greedy_decode(
                x, mask, bos_id=tokenizer.BOS_ID, eos_id=tokenizer.EOS_ID, max_len=max_len
            )
        for seq in token_seqs:
            text = tokenizer.decode(seq)
            preds.append(text if text else "अ")  # non-empty safeguard
        seq_ids.extend(batch["sequence_ids"])
        pids.extend(batch["participant_ids"])
        if "phrases" in batch:
            refs.extend(batch["phrases"])
    return preds, refs, pids, seq_ids


class _T1Stepper:
    """One optimizer step: joint CE+CTC, optional 2-view consistency, GRL signer-adversarial, AWP, EMA."""

    def __init__(
        self,
        model: Track1Translator,
        cfg: ExperimentConfig,
        criterion: Track1JointLoss,
        optimizer: torch.optim.Optimizer,
        awp: AWP,
        ema: _ModelEMA | None,
        device: torch.device,
        signer_to_idx: dict[str, int],
    ) -> None:
        self.model, self.cfg, self.crit = model, cfg, criterion
        self.opt, self.awp, self.ema, self.device = optimizer, awp, ema, device
        self.signer_to_idx = signer_to_idx
        self.use_amp = cfg.train.use_amp and device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        self.adv_w = float(cfg.model.signer_adv_weight)
        self.cons_w = float(cfg.model.consistency_weight)

    def step(self, batch: dict[str, Any], epoch: int) -> float:
        dev, cfg = self.device, self.cfg
        x = batch["features"].to(dev)
        mask = batch["mask"].to(dev)
        tgt_ids = batch["tgt_ids"].to(dev)
        tgt_in, tgt_out = tgt_ids[:, :-1], tgt_ids[:, 1:]
        ctc_targets = batch["ctc_targets"].to(dev)
        ctc_lengths = batch["ctc_lengths"].to(dev)
        lam = min(1.0, float(epoch) / float(max(1, min(25, cfg.train.epochs))))

        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
            dec, ctc, elen, pooled, s_logits = self.model.forward_ext(x, mask, tgt_in, grl_lambda=lam)
            loss, _, _ = self.crit(dec, tgt_out, ctc, elen, ctc_targets, ctc_lengths)
            if self.cons_w > 0.0 and "features_v2" in batch:
                pooled2 = self.model.embed(batch["features_v2"].to(dev), batch["mask_v2"].to(dev))
                cos = F.cosine_similarity(
                    F.normalize(pooled.float(), dim=-1), F.normalize(pooled2.float(), dim=-1), dim=-1
                )
                loss = loss + self.cons_w * (1.0 - cos).mean()
            if s_logits is not None and self.signer_to_idx:
                s_y = torch.tensor(
                    [self.signer_to_idx.get(str(p), 0) for p in batch["participant_ids"]],
                    dtype=torch.long,
                    device=dev,
                )
                loss = loss + self.adv_w * F.cross_entropy(s_logits.float(), s_y)
        loss.backward()

        if cfg.train.awp_enabled and epoch >= cfg.train.awp_start_epoch:
            self.awp.attack_step()
            with torch.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                adv_dec, adv_ctc, adv_elen = self.model(x, mask, tgt_in)
                adv_loss, _, _ = self.crit(adv_dec, tgt_out, adv_ctc, adv_elen, ctc_targets, ctc_lengths)
            self.opt.zero_grad(set_to_none=True)
            adv_loss.backward()
            self.awp.restore()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.train.grad_clip)
        self.opt.step()
        if self.ema is not None:
            self.ema.update(self.model)
        return float(loss.detach().cpu())


def _make_optimizer(model: Track1Translator, cfg: ExperimentConfig, pretrained: bool) -> torch.optim.Optimizer:
    enc_ids = {id(p) for p in model.encoder.parameters()}
    enc_params = list(model.encoder.parameters())
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    enc_lr = cfg.train.lr * 0.35 if pretrained else cfg.train.lr
    return torch.optim.AdamW(
        [{"params": enc_params, "lr": enc_lr}, {"params": rest, "lr": cfg.train.lr}],
        weight_decay=cfg.train.weight_decay,
    )


def _train_dataset(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    tokenizer: DevanagariBPETokenizer,
    seed: int,
    store: dict[str, np.ndarray],
) -> NSLContinuousDataset:
    cls = NSLContinuousTwoViewDataset if (cfg.model.consistency_weight > 0.0 and cfg.aug.enabled) else NSLContinuousDataset
    return cls(df, cfg.data, tokenizer=tokenizer, aug_cfg=cfg.aug, is_train=True, seed=seed, shared_store=store)


def train_track1_cv(
    cfg: ExperimentConfig,
    df_override: pd.DataFrame | None = None,
    folds_to_run: list[int] | None = None,
    pretrained_encoder_ckpt: str | Path | None = None,
    shared_store: dict[str, np.ndarray] | None = None,
    export_last: bool = False,
) -> dict[str, Any]:
    """Run N-fold Track 1 CV (BPE fit strictly on each fold's training sentences)."""
    seed_everything(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_t1, _, _, _ = load_aida_tables(cfg.data.data_dir)
    df = df_override.reset_index(drop=True) if df_override is not None else train_t1
    in_dim = FEATURE_DIMS[cfg.data.feature_mode]
    store = shared_store if shared_store is not None else preload_clip_store(df, cfg.data)
    print(f"[Track 1 CV] Device={device} | Clips={len(df)} | Strategy={cfg.data.split_strategy} | lambda_ctc={cfg.model.lambda_ctc}", flush=True)

    out_dir = Path(cfg.train.output_dir) / cfg.name / "track1"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = make_cv_splits(df, n_folds=cfg.data.n_folds, strategy=cfg.data.split_strategy, seed=cfg.train.seed)

    oof_preds: dict[int, str] = {}
    fold_summaries: list[dict[str, Any]] = []
    last_vocab_size = cfg.model.vocab_size

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        if folds_to_run is not None and fold_idx not in folds_to_run:
            continue

        tr_df = df.iloc[tr_idx].reset_index(drop=True)
        va_df = df.iloc[va_idx].reset_index(drop=True)

        tokenizer = DevanagariBPETokenizer.train(
            tr_df["phrase"].astype(str).tolist(),
            save_prefix=out_dir / f"bpe_fold{fold_idx}",
            vocab_size=cfg.model.vocab_size,
        )
        last_vocab_size = tokenizer.vocab_size

        tr_ds = _train_dataset(tr_df, cfg, tokenizer, cfg.train.seed + fold_idx, store)
        va_ds = NSLContinuousDataset(
            va_df, cfg.data, tokenizer=tokenizer, aug_cfg=None, is_train=False,
            seed=cfg.train.seed + fold_idx, shared_store=store,
        )
        tr_loader = DataLoader(tr_ds, batch_size=cfg.train.batch_size, shuffle=True,
                               num_workers=cfg.data.num_workers, collate_fn=collate_continuous_batch)
        va_loader = DataLoader(va_ds, batch_size=cfg.train.batch_size, shuffle=False,
                               num_workers=cfg.data.num_workers, collate_fn=collate_continuous_batch)

        signers = sorted(tr_df["participant_id"].astype(str).unique().tolist())
        signer_to_idx = {s: i for i, s in enumerate(signers)}
        num_signers = len(signers) if cfg.model.signer_adv_weight > 0.0 else 0

        model = Track1Translator(
            in_dim=in_dim, vocab_size=tokenizer.vocab_size, cfg=cfg.model,
            pad_id=tokenizer.PAD_ID, num_signers=num_signers,
        ).to(device)
        if pretrained_encoder_ckpt is not None:
            model.load_pretrained_encoder(pretrained_encoder_ckpt)
        ema_helper = _ModelEMA(model, decay=cfg.train.ema_decay) if cfg.train.ema_decay > 0.0 else None

        criterion = Track1JointLoss(pad_id=tokenizer.PAD_ID, ctc_blank_id=tokenizer.PAD_ID,
                                    lambda_ctc=cfg.model.lambda_ctc, label_smoothing=0.1)
        optimizer = _make_optimizer(model, cfg, pretrained_encoder_ckpt is not None)
        scheduler = _build_cosine_warmup_scheduler(optimizer, cfg.train.epochs, cfg.train.warmup_epochs)
        awp = AWP(model, adv_lr=cfg.train.awp_lr, adv_eps=cfg.train.awp_eps)
        stepper = _T1Stepper(model, cfg, criterion, optimizer, awp, ema_helper, device, signer_to_idx)

        epoch_scores: list[float] = []
        best_score = -1.0
        best_va_preds: list[str] = []
        best_metrics: dict[str, Any] = {}
        ckpt_path = out_dir / f"fold{fold_idx}_best.pt"

        for epoch in range(1, cfg.train.epochs + 1):
            model.train()
            for batch in tr_loader:
                stepper.step(batch, epoch)
            scheduler.step()

            eval_model = ema_helper.ema if (ema_helper is not None and epoch >= cfg.train.warmup_epochs) else model
            preds, refs, pids, _ = predict_track1_loader(
                eval_model, va_loader, tokenizer, device, max_len=cfg.model.max_decode_len
            )
            metrics = compute_track1_metrics(preds, refs, pids, data_dir=cfg.data.data_dir)
            epoch_scores.append(float(metrics["t1_score"]))
            if metrics["t1_score"] >= best_score:
                best_score = metrics["t1_score"]
                best_va_preds = preds
                best_metrics = metrics
                torch.save(
                    {
                        "model_state_dict": eval_model.state_dict(),
                        "epoch": epoch,
                        "metrics": metrics,
                        "tokenizer_model": tokenizer.model_path,
                        "config": cfg.to_dict(),
                    },
                    ckpt_path,
                )

            if epoch == 1 or epoch % 10 == 0 or epoch == cfg.train.epochs:
                print(
                    f"  [T1 Fold {fold_idx}] Ep {epoch:03d}/{cfg.train.epochs} | "
                    f"bleu4={metrics['bleu4']:.4f} rougeL={metrics['rouge_l']:.4f} "
                    f"chrf++={metrics['chrf++']:.4f} t1_score={metrics['t1_score']:.4f} (best={best_score:.4f})",
                    flush=True,
                )
                if preds and refs and (epoch % 20 == 0 or epoch == cfg.train.epochs):
                    print(f"    sample ref: '{refs[0]}' | pred: '{preds[0]}'", flush=True)

        if export_last:
            # Preselected endpoint for comparisons independent of validation peak selection.
            torch.save(
                {
                    "model_state_dict": eval_model.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics,
                    "tokenizer_model": tokenizer.model_path,
                    "config": cfg.to_dict(),
                },
                out_dir / f"fold{fold_idx}_last.pt",
            )
        for local_i, orig_i in enumerate(va_idx):
            oof_preds[int(orig_i)] = best_va_preds[local_i]
        fold_summaries.append({"fold": fold_idx, "best_t1_score": best_score, "epoch_scores": epoch_scores, "metrics": best_metrics})

    cov_idx = sorted(oof_preds.keys())
    oof_metrics = compute_track1_metrics(
        [oof_preds[i] for i in cov_idx],
        df.iloc[cov_idx]["phrase"].tolist(),
        df.iloc[cov_idx]["participant_id"].tolist(),
        data_dir=cfg.data.data_dir,
    )
    summary = {
        "experiment": cfg.name,
        "backbone": cfg.model.backbone,
        "feature_mode": cfg.data.feature_mode,
        "lambda_ctc": cfg.model.lambda_ctc,
        "vocab_size": last_vocab_size,
        "oof_metrics": oof_metrics,
        "folds": fold_summaries,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def train_track1_full_data(
    cfg: ExperimentConfig,
    seeds: list[int] | None = None,
    pretrained_encoder_ckpt: str | Path | None = None,
    df_override: pd.DataFrame | None = None,
    stop_epoch: int | None = None,
) -> list[Path]:
    """Train on 100% of Track 1 data across multiple seeds for final ensemble submission."""
    last_epoch = cfg.train.epochs if stop_epoch is None else stop_epoch
    if not 1 <= last_epoch <= cfg.train.epochs:
        raise ValueError("stop_epoch must be within the configured schedule")
    run_seeds = seeds if seeds is not None else [cfg.train.seed, cfg.train.seed + 100, cfg.train.seed + 200]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_t1, _, _, _ = load_aida_tables(cfg.data.data_dir)
    df = df_override.reset_index(drop=True) if df_override is not None else train_t1
    in_dim = FEATURE_DIMS[cfg.data.feature_mode]
    store = preload_clip_store(df, cfg.data)

    out_dir = Path(cfg.train.output_dir) / cfg.name / "track1_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = DevanagariBPETokenizer.train(
        df["phrase"].astype(str).tolist(), save_prefix=out_dir / "bpe_full", vocab_size=cfg.model.vocab_size
    )
    signers = sorted(df["participant_id"].astype(str).unique().tolist())
    signer_to_idx = {s: i for i, s in enumerate(signers)}
    num_signers = len(signers) if cfg.model.signer_adv_weight > 0.0 else 0

    saved_ckpts: list[Path] = []
    for s in run_seeds:
        print(f"[Track 1 Full-Data] Training seed={s} on all {len(df)} clips (export epoch {last_epoch}, schedule {cfg.train.epochs})...", flush=True)
        seed_everything(s)
        ds = _train_dataset(df, cfg, tokenizer, s, store)
        loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True,
                            num_workers=cfg.data.num_workers, collate_fn=collate_continuous_batch)
        model = Track1Translator(
            in_dim=in_dim, vocab_size=tokenizer.vocab_size, cfg=cfg.model,
            pad_id=tokenizer.PAD_ID, num_signers=num_signers,
        ).to(device)
        if pretrained_encoder_ckpt is not None:
            model.load_pretrained_encoder(pretrained_encoder_ckpt)
        ema_helper = _ModelEMA(model, decay=cfg.train.ema_decay) if cfg.train.ema_decay > 0.0 else None

        criterion = Track1JointLoss(pad_id=tokenizer.PAD_ID, ctc_blank_id=tokenizer.PAD_ID,
                                    lambda_ctc=cfg.model.lambda_ctc, label_smoothing=0.1)
        optimizer = _make_optimizer(model, cfg, pretrained_encoder_ckpt is not None)
        scheduler = _build_cosine_warmup_scheduler(optimizer, cfg.train.epochs, cfg.train.warmup_epochs)
        awp = AWP(model, adv_lr=cfg.train.awp_lr, adv_eps=cfg.train.awp_eps)
        stepper = _T1Stepper(model, cfg, criterion, optimizer, awp, ema_helper, device, signer_to_idx)

        last_loss = 0.0
        for epoch in range(1, last_epoch + 1):
            model.train()
            for batch in loader:
                last_loss = stepper.step(batch, epoch)
            scheduler.step()
            if epoch == 1 or epoch % 10 == 0 or epoch == last_epoch:
                print(f"  [T1 Seed {s}] Ep {epoch:03d}/{cfg.train.epochs} | last_loss={last_loss:.4f}", flush=True)

        export_model = ema_helper.ema if ema_helper is not None and (stop_epoch is None or last_epoch >= cfg.train.warmup_epochs) else model
        ckpt_path = out_dir / f"seed{s}_final.pt"
        torch.save(
            {
                "model_state_dict": export_model.state_dict(),
                "epoch": last_epoch, "seed": s,
                "tokenizer_model": tokenizer.model_path,
                "config": cfg.to_dict(),
            },
            ckpt_path,
        )
        saved_ckpts.append(ckpt_path)

    return saved_ckpts
