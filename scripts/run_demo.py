"""CLI entrypoint for replaying an AIDA .npz sequence with real model inference + 80-pt skeleton HUD."""

import argparse

from aida_nsl.config import load_config
from aida_nsl.demo.visualizer import replay_npz_to_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 80-point NSL skeleton demo video.")
    parser.add_argument("--npz", required=True, help="Path to an AIDA .npz landmark file.")
    parser.add_argument("--ckpt", default=None, help="Optional trained Track 2 or Track 1 checkpoint.")
    parser.add_argument("--config", default="configs/track2_isolated.yaml", help="Config matching --ckpt.")
    parser.add_argument("--text", default="नमस्ते", help="Fallback overlay if --ckpt is omitted.")
    parser.add_argument("--out", default="outputs/demo_preview.mp4")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.ckpt else None
    out = replay_npz_to_video(
        args.npz, args.out, prediction_text=args.text, ckpt_path=args.ckpt, cfg=cfg
    )
    print(f"Demo video saved to: {out}")


if __name__ == "__main__":
    main()
