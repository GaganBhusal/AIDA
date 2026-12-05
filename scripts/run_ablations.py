"""CLI entrypoint for the 3-Phase Ablation Suite & Paper Report Generator."""

import argparse

from aida_nsl.config import load_config
from aida_nsl.evaluation.ablations import run_ablation_suite
from aida_nsl.evaluation.reporting import generate_ablation_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-Phase AIDA NSL Ablations.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--fast", action="store_true", help="Run fast 1-fold, 2-epoch smoke ablation.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results = run_ablation_suite(cfg, fast_mode=args.fast)
    report_path = generate_ablation_report(results, out_dir=f"{cfg.train.output_dir}/reports")
    print(f"Ablation report written to: {report_path}")


if __name__ == "__main__":
    main()
