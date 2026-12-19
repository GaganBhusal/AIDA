#!/usr/bin/env bash
# Compare masking with and without vocabulary restriction. Fixed budgets and split IDs.
set -euo pipefail
p="${AIDA_PY:-python}"
"$p" -u scripts/train_stream_lab.py --resume --arms all shared mask all_mask --seeds 137 --splits fold0 fold1 retro fold2 fold3 fold4
"$p" -u scripts/train_stream_lab.py --resume --arms all_mask --seeds 42 --splits fold0 fold1 retro fold2 fold3 fold4
"$p" -u scripts/train_stream_lab.py --resume --arms all shared mask all_mask --seeds 42 --splits test group0 group1 group2 group3 group4
