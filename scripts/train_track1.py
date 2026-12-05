"""CLI entrypoint for Track 1 (Continuous Sign Translation) CV or Full-Data training."""

import argparse
import json

from aida_nsl.config import load_config
from aida_nsl.training.trainer_track1 import train_track1_cv, train_track1_full_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track 1 NSL Translation.")
    parser.add_argument("--config", default="configs/track1_continuous.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--pretrained-encoder", default=None)
    parser.add_argument("--full-data", action="store_true", help="Train on 100% of train_t1 across seeds.")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs

    if args.full_data:
        ckpts = train_track1_full_data(
            cfg, seeds=args.seeds, pretrained_encoder_ckpt=args.pretrained_encoder
        )
        print(json.dumps({"saved_checkpoints": [str(p) for p in ckpts]}, indent=2))
    else:
        summary = train_track1_cv(
            cfg, folds_to_run=args.folds, pretrained_encoder_ckpt=args.pretrained_encoder
        )
        print(json.dumps(summary["oof_metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
