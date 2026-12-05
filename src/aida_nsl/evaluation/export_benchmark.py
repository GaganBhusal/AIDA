"""ONNX export, numerical parity verification, and CPU latency benchmarking (<25 ms/frame target)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_track2_to_onnx(
    model: nn.Module,
    in_dim: int,
    out_path: str | Path,
    seq_len: int = 64,
    opset: int = 17,
) -> dict[str, Any]:
    """Export Track 2 model to ONNX and verify numerical parity against PyTorch."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    dummy_x = torch.randn(1, seq_len, in_dim, dtype=torch.float32)
    dummy_mask = torch.ones(1, seq_len, dtype=torch.bool)

    torch.onnx.export(
        model_cpu,
        (dummy_x, dummy_mask),
        str(out_path),
        input_names=["features", "mask"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch", 1: "seq_len"},
            "mask": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = model_cpu(dummy_x, dummy_mask).numpy()

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["logits"],
        {"features": dummy_x.numpy(), "mask": dummy_mask.numpy()},
    )[0]

    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    return {
        "onnx_path": str(out_path),
        "max_abs_diff": max_abs_diff,
        "parity_ok": max_abs_diff < 1e-3,
    }


def benchmark_onnx_cpu_latency(
    onnx_path: str | Path,
    in_dim: int,
    seq_len: int = 64,
    warmup: int = 10,
    n_runs: int = 50,
) -> dict[str, float | bool]:
    """Measure CPU ONNX Runtime latency (ms per sequence and per frame)."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    x = np.random.randn(1, seq_len, in_dim).astype(np.float32)
    mask = np.ones((1, seq_len), dtype=bool)
    feed = {"features": x, "mask": mask}

    for _ in range(warmup):
        sess.run(["logits"], feed)

    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(["logits"], feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms)
    mean_seq_ms = float(np.mean(arr))
    p95_seq_ms = float(np.percentile(arr, 95))
    ms_per_frame = mean_seq_ms / float(seq_len)
    return {
        "seq_len": float(seq_len),
        "mean_seq_ms": mean_seq_ms,
        "p95_seq_ms": p95_seq_ms,
        "ms_per_frame": ms_per_frame,
        "fps": 1000.0 / max(ms_per_frame, 1e-6),
        "meets_25ms_target": ms_per_frame < 25.0,
    }
