"""80-point skeletal bone visualizer & real-checkpoint Devanagari HUD demo."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from aida_nsl.config import ExperimentConfig
from aida_nsl.data.aida_dataset import load_aida_tables, load_normalized_clip, normalized_clip_to_features
from aida_nsl.data.landmarks_spec import (
    SLICE_EYE_NOSE,
    SLICE_LHAND,
    SLICE_LIPS,
    SLICE_POSE,
    SLICE_RHAND,
)
from aida_nsl.data.preprocessing import FEATURE_DIMS, filter_to_80, load_aida_npz
from aida_nsl.data.tokenizer import DevanagariBPETokenizer
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.models.track2_model import Track2Classifier

# MediaPipe 21-point hand skeleton bone edges
_HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# Upper-body pose edges inside 80-pt slice (72..79: L_sh, R_sh, L_el, R_el, L_wr, R_wr, L_hip, R_hip)
_POSE_EDGES_LOCAL = [
    (0, 1),  # shoulder bridge
    (0, 2), (2, 4),  # left arm
    (1, 3), (3, 5),  # right arm
    (0, 6), (1, 7), (6, 7),  # torso box
]


def _find_devanagari_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _valid_px(pt: np.ndarray, width: int, height: int) -> tuple[int, int] | None:
    x, y = float(pt[0]), float(pt[1])
    if np.isnan(x) or np.isnan(y) or (x == 0.0 and y == 0.0):
        return None
    return int(np.clip(x * width, 0, width - 1)), int(np.clip(y * height, 0, height - 1))


def render_skeleton_frame(
    pts_80: np.ndarray,
    width: int = 720,
    height: int = 540,
    title: str = "AIDA 2026 NSL — Team 32Bit",
    prediction_text: str = "",
    latency_ms: float | None = None,
) -> np.ndarray:
    """Render an (80, 3) frame with anatomical bone connections & Devanagari HUD."""
    panel = np.full((height, width, 3), 18, dtype=np.uint8)

    def _draw_edges(sub: np.ndarray, edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int = 2) -> None:
        for i, j in edges:
            p1 = _valid_px(sub[i], width, height)
            p2 = _valid_px(sub[j], width, height)
            if p1 is not None and p2 is not None:
                cv2.line(panel, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    def _draw_points(sl: slice, color: tuple[int, int, int], radius: int = 4) -> None:
        for pt in pts_80[sl]:
            px_py = _valid_px(pt, width, height)
            if px_py is not None:
                cv2.circle(panel, px_py, radius, color, -1, lineType=cv2.LINE_AA)

    _draw_edges(pts_80[SLICE_POSE], _POSE_EDGES_LOCAL, (100, 116, 139), thickness=2)
    _draw_edges(pts_80[SLICE_LHAND], _HAND_EDGES, (34, 197, 94), thickness=2)
    _draw_edges(pts_80[SLICE_RHAND], _HAND_EDGES, (236, 72, 153), thickness=2)

    _draw_points(SLICE_POSE, (148, 163, 184), radius=5)
    _draw_points(SLICE_LIPS, (251, 146, 60), radius=3)
    _draw_points(SLICE_EYE_NOSE, (56, 189, 248), radius=3)
    _draw_points(SLICE_LHAND, (74, 222, 128), radius=4)
    _draw_points(SLICE_RHAND, (244, 114, 182), radius=4)

    img = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font_sm = _find_devanagari_font(18)
    font_lg = _find_devanagari_font(26)

    draw.rectangle([(0, 0), (width, 84)], fill=(15, 23, 42))
    draw.text((16, 10), title, font=font_sm, fill=(203, 213, 225))
    if prediction_text:
        draw.text((16, 38), f"Prediction: {prediction_text}", font=font_lg, fill=(74, 222, 128))
    if latency_ms is not None:
        draw.text((width - 230, 10), f"Inference: {latency_ms:.3f} ms/f", font=font_sm, fill=(250, 204, 21))

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


@torch.no_grad()
def infer_npz_with_checkpoint(
    npz_path: str | Path,
    ckpt_path: str | Path,
    cfg: ExperimentConfig,
) -> tuple[str, float]:
    """Run real trained Track 2 or Track 1 model inference on an .npz sequence and measure ms/frame."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_norm = load_normalized_clip(
        npz_path,
        feature_mode=cfg.data.feature_mode,  # type: ignore[arg-type]
        max_seq_len=cfg.data.max_seq_len,
        canonical_len=cfg.data.canonical_len,
        canonicalize_chirality=cfg.data.canonicalize_chirality,
    )
    feats = normalized_clip_to_features(
        p_norm,
        cfg.data.feature_mode,  # type: ignore[arg-type]
        scrub_biometrics=cfg.data.scrub_signer_biometrics,
    )
    T = max(1, feats.shape[0])
    x = torch.from_numpy(feats).unsqueeze(0).to(device)
    mask = torch.ones((1, T), dtype=torch.bool, device=device)

    state = torch.load(ckpt_path, map_location=device)
    in_dim = FEATURE_DIMS[cfg.data.feature_mode]

    if "tokenizer_model" in state or cfg.task == "track1":
        tok = DevanagariBPETokenizer(state["tokenizer_model"])
        model_t1 = Track1Translator(in_dim=in_dim, vocab_size=tok.vocab_size, cfg=cfg.model, pad_id=tok.PAD_ID).to(device)
        model_t1.load_state_dict(state["model_state_dict"])
        model_t1.eval()
        t0 = time.perf_counter()
        ids = model_t1.beam_search_decode(x, mask, bos_id=tok.BOS_ID, eos_id=tok.EOS_ID, max_len=cfg.model.max_decode_len)[0]
        ms_per_frame = ((time.perf_counter() - t0) * 1000.0) / float(T)
        return tok.decode(ids) or "अ", ms_per_frame

    _, _, _, sign_map = load_aida_tables(cfg.data.data_dir)
    idx_to_sign = {v: k for k, v in sign_map.items()}
    model_t2 = Track2Classifier(in_dim=in_dim, num_classes=len(sign_map), cfg=cfg.model).to(device)
    model_t2.load_state_dict(state["model_state_dict"], strict=False)
    model_t2.eval()
    t0 = time.perf_counter()
    probs = torch.softmax(model_t2(x, mask).float(), dim=-1)[0]
    ms_per_frame = ((time.perf_counter() - t0) * 1000.0) / float(T)
    top_id = int(probs.argmax().item())
    conf = float(probs[top_id].item())
    return f"{idx_to_sign[top_id]} ({conf * 100:.1f}%)", ms_per_frame


def replay_npz_to_video(
    npz_path: str | Path,
    out_mp4: str | Path,
    prediction_text: str = "नमस्ते",
    fps: int = 25,
    ckpt_path: str | Path | None = None,
    cfg: ExperimentConfig | None = None,
) -> Path:
    """Render an AIDA .npz sequence to an MP4 demo video (running live model inference if ckpt_path given)."""
    infer_ms: float | None = None
    if ckpt_path is not None and cfg is not None:
        prediction_text, infer_ms = infer_npz_with_checkpoint(npz_path, ckpt_path, cfg)

    seq_543 = load_aida_npz(npz_path)
    seq_80 = filter_to_80(seq_543)
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (720, 540))
    for t in range(seq_80.shape[0]):
        t0 = time.perf_counter()
        lat = infer_ms if infer_ms is not None else (time.perf_counter() - t0) * 1000.0
        frame = render_skeleton_frame(
            seq_80[t],
            prediction_text=prediction_text,
            latency_ms=lat,
        )
        writer.write(frame)
    writer.release()
    return out_path
