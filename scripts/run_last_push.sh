#!/usr/bin/env bash
# Last-push diverse paradigm sprint (~1.1h on RTX 5050):
#   1. No-GRL, un-scrubbed bidirectional 256d Squeezeformer T2 (2 seeds)
#   2. Fine-grained char/syllable BPE-80 + strong CTC (0.6) + No-GRL T1 (3 seeds)
#   3. Build outputs/submission_last_push.csv across all 13 T2 + 14 T1 checkpoints
set -e
cd "$(dirname "$0")/.."

# ---- Step 1: No-GRL, un-scrubbed Track 2 (2 seeds, ~40 min) ----
python scripts/train_track2.py --config configs/track2_squeezeformer_nogrl.yaml --full-data --seeds 42 142

# ---- Step 2: BPE-80 + strong CTC + No-GRL Track 1 (3 seeds, ~25 min) ----
python scripts/train_track1.py \
  --config configs/track1_char80_ctc.yaml \
  --pretrained-encoder outputs/squeezeformer_nogrl_track2/track2_full/seed42_final.pt \
  --full-data --seeds 42 142 242

# ---- Step 3: Build final combined submission ----
python scripts/generate_submission.py \
  --t2-config configs/track2_isolated.yaml \
  --t1-config configs/track1_continuous.yaml \
  --t2-ckpts outputs/squeezeformer_nogrl_track2/track2_full/seed42_final.pt \
             outputs/squeezeformer_nogrl_track2/track2_full/seed142_final.pt \
             outputs/squeezeformer_bidir_track2/track2_full/seed42_final.pt \
             outputs/squeezeformer_bidir_track2/track2_full/seed142_final.pt \
             outputs/squeezeformer_track2/track2_full/seed42_final.pt \
             outputs/squeezeformer_track2/track2_full/seed142_final.pt \
             outputs/squeezeformer_track2/track2_full/seed242_final.pt \
             outputs/transformer_bn_track2/track2_full/seed42_final.pt \
             outputs/transformer_bn_track2/track2_full/seed142_final.pt \
             outputs/transformer_track2/track2_full/seed42_final.pt \
             outputs/transformer_track2/track2_full/seed142_final.pt \
             outputs/bilstm_track2/track2_full/seed42_final.pt \
             outputs/bilstm_track2/track2_full/seed142_final.pt \
  --t2-weights 3.5 3.5 2.5 2.5 2 2 2 1.5 1.5 1 1 0.5 0.5 \
  --t1-ckpts outputs/squeezeformer_char80_track1/track1_full/seed*_final.pt \
             outputs/squeezeformer_bidir_track1/track1_full/seed*_final.pt \
             outputs/transformer_track1/track1_full/seed*_final.pt \
             outputs/squeezeformer_track1/track1_full/seed*_final.pt \
  --beam-size 1 \
  --out outputs/submission_last_push.csv
