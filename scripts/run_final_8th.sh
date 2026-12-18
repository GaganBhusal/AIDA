#!/usr/bin/env bash
# Surgical 8th & final submission (~35 min total -> finishes ~23:45 before 23:59):
#   1. 3rd seed (242) of the winning No-GRL un-scrubbed Track 2 model (~18 min)
#   2. 2 seeds (42, 142) of No-GRL un-scrubbed BPE-192 Track 1 (~16 min)
#   3. Ensemble ALL models from 0.11368 + the 3 new checkpoints (keeping BPE-192!)
set -e
cd "$(dirname "$0")/.."

# ---- Step 1: 3rd seed of No-GRL Track 2 (~18 min) ----
python scripts/train_track2.py --config configs/track2_squeezeformer_nogrl.yaml --full-data --seeds 242

# ---- Step 2: No-GRL BPE-192 Track 1 (2 seeds, ~16 min) ----
python scripts/train_track1.py \
  --config configs/track1_nogrl_bpe192.yaml \
  --pretrained-encoder outputs/squeezeformer_nogrl_track2/track2_full/seed42_final.pt \
  --full-data --seeds 42 142

# ---- Step 3: Build final 8th submission (strict superset of 0.11368) ----
python scripts/generate_submission.py \
  --t2-config configs/track2_isolated.yaml \
  --t1-config configs/track1_continuous.yaml \
  --t2-ckpts outputs/squeezeformer_nogrl_track2/track2_full/seed42_final.pt \
             outputs/squeezeformer_nogrl_track2/track2_full/seed142_final.pt \
             outputs/squeezeformer_nogrl_track2/track2_full/seed242_final.pt \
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
  --t2-weights 3 3 3 2.5 2.5 2 2 2 1.5 1.5 1 1 0.5 0.5 \
  --t1-ckpts outputs/squeezeformer_nogrl_bpe192_track1/track1_full/seed*_final.pt \
             outputs/squeezeformer_char80_track1/track1_full/seed*_final.pt \
             outputs/squeezeformer_bidir_track1/track1_full/seed*_final.pt \
             outputs/transformer_track1/track1_full/seed*_final.pt \
             outputs/squeezeformer_track1/track1_full/seed*_final.pt \
  --beam-size 1 \
  --out outputs/submission_final_8th.csv
