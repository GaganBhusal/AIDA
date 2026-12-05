"""End-to-end tests for ONNX export, CPU latency (<25 ms/frame), ablations, submission, and demo."""

from pathlib import Path

from aida_nsl.config import AugConfig, DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.demo.visualizer import replay_npz_to_video
from aida_nsl.evaluation.ablations import run_ablation_suite
from aida_nsl.evaluation.export_benchmark import (
    benchmark_onnx_cpu_latency,
    export_track2_to_onnx,
)
from aida_nsl.evaluation.reporting import generate_ablation_report
from aida_nsl.evaluation.submission import generate_kaggle_submission
from aida_nsl.models.track2_model import Track2Classifier
from aida_nsl.training.trainer_track1 import train_track1_full_data
from aida_nsl.training.trainer_track2 import train_track2_full_data


def test_onnx_export_parity_and_cpu_latency_under_25ms(tmp_path: Path) -> None:
    cfg = ModelConfig(backbone="squeezeformer", d_model=192, num_stages=4, kernel_size=17, num_heads=8, use_cosine_head=True)
    model = Track2Classifier(in_dim=830, num_classes=1498, cfg=cfg)
    onnx_path = tmp_path / "squeezeformer_t2.onnx"

    parity = export_track2_to_onnx(model, in_dim=830, out_path=onnx_path, seq_len=64)
    assert parity["parity_ok"], f"ONNX parity failed: max_abs_diff={parity['max_abs_diff']}"

    bench = benchmark_onnx_cpu_latency(onnx_path, in_dim=830, seq_len=64, warmup=5, n_runs=20)
    assert bench["meets_25ms_target"], f"Exceeded 25 ms/frame: {bench['ms_per_frame']:.3f} ms"


def test_ablation_suite_and_report_smoke(tmp_path: Path) -> None:
    data_dir = Path("/home/yayy/My/Codeeeeee/AIDA/aida-2026-nsl-semifinal")
    if not data_dir.exists():
        return
    train_t1, train_t2, _, _ = load_aida_tables(data_dir)

    cfg = ExperimentConfig(
        name="ablation_smoke",
        data=DataConfig(data_dir=str(data_dir), max_seq_len=64, n_folds=2, split_strategy="group_kfold", num_workers=0),
        aug=AugConfig(enabled=True),
        model=ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, kernel_size=7, num_heads=4, vocab_size=96),
        train=TrainConfig(epochs=2, batch_size=8, awp_enabled=True, awp_start_epoch=2, output_dir=str(tmp_path / "out")),
    )
    results = run_ablation_suite(
        cfg,
        fast_mode=True,
        df_t2_override=train_t2.iloc[:24].copy(),
        df_t1_override=train_t1.iloc[:16].copy(),
    )
    assert len(results["phase1_features"]) == 4
    assert len(results["phase2_backbones"]) == 3
    assert len(results["phase3_regularization"]) == 4

    report_md = generate_ablation_report(results, out_dir=tmp_path / "out" / "reports")
    assert report_md.exists()
    assert (tmp_path / "out" / "reports" / "ablation_tables.tex").exists()
    assert (tmp_path / "out" / "reports" / "phase2_latency_vs_f1.png").exists()


def test_full_data_ensemble_submission_and_live_ckpt_demo(tmp_path: Path) -> None:
    data_dir = Path("/home/yayy/My/Codeeeeee/AIDA/aida-2026-nsl-semifinal")
    if not data_dir.exists():
        return
    train_t1, train_t2, _, _ = load_aida_tables(data_dir)

    cfg_t2 = ExperimentConfig(
        name="sub_t2",
        task="track2",
        data=DataConfig(data_dir=str(data_dir), max_seq_len=64, n_folds=2, num_workers=0),
        aug=AugConfig(enabled=False),
        model=ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, kernel_size=7, num_heads=4),
        train=TrainConfig(epochs=1, batch_size=8, awp_enabled=False, output_dir=str(tmp_path / "out")),
    )
    t2_ckpts = train_track2_full_data(cfg_t2, seeds=[1, 2], df_override=train_t2.iloc[:16].copy())

    cfg_t1 = ExperimentConfig(
        name="sub_t1",
        task="track1",
        data=DataConfig(data_dir=str(data_dir), max_seq_len=64, n_folds=2, num_workers=0),
        aug=AugConfig(enabled=False),
        model=ModelConfig(backbone="squeezeformer", d_model=64, num_stages=2, kernel_size=7, num_heads=4, vocab_size=96),
        train=TrainConfig(epochs=1, batch_size=8, awp_enabled=False, output_dir=str(tmp_path / "out")),
    )
    t1_ckpts = train_track1_full_data(
        cfg_t1,
        seeds=[1, 2],
        pretrained_encoder_ckpt=t2_ckpts[0],
        df_override=train_t1.iloc[:16].copy(),
    )

    sub_df = generate_kaggle_submission(
        cfg_t2,
        cfg_t1,
        t2_ckpts=t2_ckpts,
        t1_ckpts=t1_ckpts,
        out_csv=tmp_path / "submission.csv",
        beam_size=1,
    )
    assert len(sub_df) == 173
    assert list(sub_df.columns) == ["sequence_id", "task_type", "prediction"]

    npz_file = data_dir / train_t2["path"].iloc[0]
    mp4_path = replay_npz_to_video(
        npz_file,
        tmp_path / "preview.mp4",
        ckpt_path=t2_ckpts[0],
        cfg=cfg_t2,
    )
    assert mp4_path.exists() and mp4_path.stat().st_size > 1000
