#!/usr/bin/env bash
# Rebuild the local Track 2 experiments using the existing BiLSTM checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
for stage in finals_alignment score_finals_alignment finals_temporal finals_rerank finals_dual_verifier; do
    "${AIDA_PY:-python}" -u "scripts/$stage.py"
done
