"""CLI entrypoint for Track 2 (Isolated Sign Recognition) CV or Full-Data training."""

import argparse
import json

from aida_nsl.config import load_config
from aida_nsl.training.trainer_track2 import train_track2_cv, train_track2_full_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track 2 NSL Recognition.")
    parser.add_argument("--config", default="configs/track2_isolated.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--full-data", action="store_true", help="Train on 100% of train_t2 across seeds.")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs

    if args.full_data:
        ckpts = train_track2_full_data(cfg, seeds=args.seeds)
        print(json.dumps({"saved_checkpoints": [str(p) for p in ckpts]}, indent=2))
    else:
        summary = train_track2_cv(cfg, folds_to_run=args.folds)
        print(json.dumps(summary["oof_metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
