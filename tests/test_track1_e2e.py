"""Tests for Devanagari BPE tokenizer, Track 1 Decoder+CTC model, and E2E training."""

from pathlib import Path

import torch

from aida_nsl.config import AugConfig, DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.training.losses import Track1JointLoss
from aida_nsl.training.trainer_track1 import train_track1_cv


def test_devanagari_bpe_roundtrip(tmp_path: Path) -> None:
    phrases = ["म घर जान्छु", "तपाईंको नाम के हो", "म आज विद्यालय जान्छु", "मेरो भाउजुले राम्रो हेरचाह गर्नुहुन्छ"]
    tok = DevanagariBPETokenizer.train(phrases, save_prefix=tmp_path / "bpe", vocab_size=128)
    ids = tok.encode("म आज विद्यालय जान्छु", add_bos=True, add_eos=True)
    assert ids[0] == tok.BOS_ID and ids[-1] == tok.EOS_ID
    decoded = tok.decode(ids)
    assert decoded == "म आज विद्यालय जान्छु"


def test_track1_joint_loss_and_decoding() -> None:
    cfg = ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, num_heads=4, kernel_size=7, decoder_layers=2)
    model = Track1Translator(in_dim=830, vocab_size=64, cfg=cfg, pad_id=0)
    x = torch.randn(2, 40, 830)
    mask = torch.ones(2, 40, dtype=torch.bool)
    tgt_ids = torch.tensor([[1, 5, 6, 7, 2, 0], [1, 8, 9, 2, 0, 0]], dtype=torch.long)

    dec_logits, ctc_logits, enc_lengths = model(x, mask, tgt_ids[:, :-1])
    assert dec_logits.shape == (2, 5, 64)
    assert ctc_logits.shape == (2, 20, 64)  # 2x downsampled

    loss_fn = Track1JointLoss(pad_id=0, ctc_blank_id=0, lambda_ctc=0.3)
    total, l_ce, l_ctc = loss_fn(
        dec_logits,
        tgt_ids[:, 1:],
        ctc_logits,
        enc_lengths,
        torch.tensor([5, 6, 7, 8, 9], dtype=torch.long),
        torch.tensor([3, 2], dtype=torch.long),
    )
    total.backward()
    assert torch.isfinite(total)

    greedy = model.greedy_decode(x, mask, max_len=10)
    beam = model.beam_search_decode(x, mask, max_len=10, beam_size=2)
    joint_single = Track1Translator.joint_ensemble_decode([model], x, mask, max_len=10)
    joint_pair = Track1Translator.joint_ensemble_decode([model, model], x, mask, max_len=10)
    assert len(greedy) == 2 and len(beam) == 2
    assert joint_single == greedy
    assert joint_pair == greedy


def test_track1_e2e_smoke_on_real_aida(tmp_path: Path) -> None:
    data_dir = Path("/home/yayy/My/Codeeeeee/AIDA/aida-2026-nsl-semifinal")
    if not data_dir.exists():
        return
    train_t1, _, _, _ = load_aida_tables(data_dir)
    sub_df = train_t1.iloc[:20].copy()

    cfg = ExperimentConfig(
        name="smoke_t1",
        task="track1",
        data=DataConfig(data_dir=str(data_dir), max_seq_len=96, n_folds=2, split_strategy="group_kfold"),
        aug=AugConfig(enabled=True),
        model=ModelConfig(
            backbone="squeezeformer",
            d_model=64,
            num_stages=2,
            num_heads=4,
            kernel_size=7,
            decoder_layers=2,
            vocab_size=96,
            lambda_ctc=0.3,
        ),
        train=TrainConfig(
            epochs=2,
            batch_size=8,
            awp_enabled=False,
            output_dir=str(tmp_path / "outputs"),
        ),
    )
    summary = train_track1_cv(cfg, df_override=sub_df, folds_to_run=[0])
    assert "oof_metrics" in summary
    assert 0.0 <= summary["oof_metrics"]["t1_score"] <= 1.0
    assert (tmp_path / "outputs" / "smoke_t1" / "track1" / "fold0_best.pt").exists()
