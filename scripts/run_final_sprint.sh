#!/usr/bin/env bash
# Final-day high-diversity sprint (~2.2h on RTX 5050):
#   1. Bidirectional 256d Squeezeformer T2 (2 seeds) -> feeds T2 + T1
#   2. Input-BN Transformer T2 (2 seeds) -> fixes 20x coord/vel imbalance + feeds T1
#   3. Bidirectional 256d Squeezeformer T1 (vocab=128, 3 seeds)
#   4. Input-BN Transformer T1 (vocab=128, 3 seeds)
#   5. Rebuild final ensemble submission.csv with step-by-step T1 joint decoding + MBR
set -e
cd "$(dirname "$0")/.."

# ---- Step 1: Bidirectional 256d Squeezeformer (Track 2, full-data) ----
python scripts/train_track2.py --config configs/track2_squeezeformer_bidir.yaml --full-data --seeds 42 142

# ---- Step 2: Input-BN Transformer (Track 2, full-data) ----
python scripts/train_track2.py --config configs/track2_transformer_bn.yaml --full-data --seeds 42 142

# ---- Step 3: Bidirectional 256d Squeezeformer (Track 1, BPE-128, full-data) ----
python scripts/train_track1.py \
  --config configs/track1_bidir_bpe128.yaml \
  --pretrained-encoder outputs/squeezeformer_bidir_track2/track2_full/seed42_final.pt \
  --full-data --seeds 42 142 242

# ---- Step 4: Input-BN Transformer (Track 1, BPE-128, full-data) ----
python scripts/train_track1.py \
  --config configs/track1_transformer.yaml \
  --pretrained-encoder outputs/transformer_bn_track2/track2_full/seed42_final.pt \
  --full-data --seeds 42 142 242

# ---- Step 5: Final Multi-Architecture + Multi-Vocab Submission ----
python scripts/generate_submission.py \
  --t2-config configs/track2_isolated.yaml \
  --t1-config configs/track1_continuous.yaml \
  --t2-ckpts outputs/squeezeformer_track2/track2_full/seed42_final.pt \
             outputs/squeezeformer_track2/track2_full/seed142_final.pt \
             outputs/squeezeformer_track2/track2_full/seed242_final.pt \
             outputs/squeezeformer_bidir_track2/track2_full/seed42_final.pt \
             outputs/squeezeformer_bidir_track2/track2_full/seed142_final.pt \
             outputs/transformer_bn_track2/track2_full/seed42_final.pt \
             outputs/transformer_bn_track2/track2_full/seed142_final.pt \
             outputs/transformer_track2/track2_full/seed42_final.pt \
             outputs/transformer_track2/track2_full/seed142_final.pt \
             outputs/bilstm_track2/track2_full/seed42_final.pt \
             outputs/bilstm_track2/track2_full/seed142_final.pt \
  --t2-weights 2 2 2 2.5 2.5 1.5 1.5 1 1 0.5 0.5 \
  --t1-ckpts outputs/squeezeformer_track1/track1_full/seed*_final.pt \
             outputs/squeezeformer_bidir_track1/track1_full/seed*_final.pt \
             outputs/transformer_track1/track1_full/seed*_final.pt \
  --beam-size 1 \
  --out outputs/submission_final_sprint.csv
