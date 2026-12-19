#!/usr/bin/env bash
set -euo pipefail
p="${AIDA_PY:-python}"
"$p" -u scripts/train_stream_lab.py --resume --arms all_speed speed --seeds 42 137 --splits fold0 fold1 retro fold2 fold3 fold4 test
"$p" -u scripts/train_stream_lab.py --resume --arms all_speed speed --seeds 42 --splits group0 group1 group2 group3 group4
"$p" -u scripts/train_stream_lab.py --resume --arms all shared speed all_speed --seeds 2026 --splits fold0 fold1 retro fold2 fold3 fold4
