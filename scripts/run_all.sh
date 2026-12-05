#!/usr/bin/env bash
# Full final pipeline: Task 2 (3 architectures) -> Task 1 (5 seeds) -> submission.csv
# Usage: bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."

# ---- Task 2: Squeezeformer (main model, already trained earlier -> skip with SKIP_SQUEEZE=1) ----
if [ -z "$SKIP_SQUEEZE" ]; then
  python scripts/train_track2.py --config configs/track2_isolated.yaml --full-data --seeds 42 142 242
fi

# ---- Task 2: extra architectures for the ensemble ----
python scripts/train_track2.py --config configs/track2_transformer.yaml --full-data --seeds 42 142
python scripts/train_track2.py --config configs/track2_bilstm.yaml --full-data --seeds 42 142

# ---- Task 1: 5 seeds (2-view consistency + signer-adversarial), init from Task 2 encoder ----
python scripts/train_track1.py \
  --config configs/track1_continuous.yaml \
  --pretrained-encoder outputs/squeezeformer_track2/track2_full/seed42_final.pt \
  --full-data --seeds 42 142 242 342 442

# ---- Build submission (Squeezeformer weight 2, others weight 1) ----
python scripts/generate_submission.py \
  --t2-config configs/track2_isolated.yaml \
  --t1-config configs/track1_continuous.yaml \
  --t2-ckpts outputs/squeezeformer_track2/track2_full/seed42_final.pt \
             outputs/squeezeformer_track2/track2_full/seed142_final.pt \
             outputs/squeezeformer_track2/track2_full/seed242_final.pt \
             outputs/transformer_track2/track2_full/seed42_final.pt \
             outputs/transformer_track2/track2_full/seed142_final.pt \
             outputs/bilstm_track2/track2_full/seed42_final.pt \
             outputs/bilstm_track2/track2_full/seed142_final.pt \
  --t2-weights 2 2 2 1 1 1 1 \
  --t1-ckpts outputs/squeezeformer_track1/track1_full/seed*_final.pt \
  --beam-size 5 \
  --out outputs/submission.csv
