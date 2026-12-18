"""CLI entrypoint to generate and validate Kaggle submission.csv."""

import argparse
from pathlib import Path

from aida_nsl.config import load_config
from aida_nsl.evaluation.submission import generate_kaggle_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AIDA 2026 Kaggle submission.csv.")
    parser.add_argument("--t2-config", default="configs/track2_isolated.yaml")
    parser.add_argument("--t1-config", default="configs/track1_continuous.yaml")
    parser.add_argument("--t2-ckpts", nargs="+", required=True)
    parser.add_argument("--t1-ckpts", nargs="+", required=True)
    parser.add_argument("--out", default="outputs/submission.csv")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--no-t1-joint", action="store_true", help="Disable shared-vocab joint log-prob decoding.")
    parser.add_argument("--t2-weights", type=float, nargs="*", default=None, help="Optional weight per --t2-ckpts entry.")
    args = parser.parse_args()

    cfg_t2 = load_config(args.t2_config)
    cfg_t1 = load_config(args.t1_config)
    sub = generate_kaggle_submission(
        cfg_t2,
        cfg_t1,
        t2_ckpts=[Path(p) for p in args.t2_ckpts],
        t1_ckpts=[Path(p) for p in args.t1_ckpts],
        out_csv=args.out,
        beam_size=args.beam_size,
        t2_weights=args.t2_weights,
        t1_joint=not args.no_t1_joint,
    )
    print(f"Saved validated submission ({len(sub)} rows) to {args.out}")


if __name__ == "__main__":
    main()
