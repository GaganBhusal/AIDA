#!/usr/bin/env bash
# Requires the prior local pose, hold and review caches and the ML environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 POSE_RUN=warp_study
unset DEEP_RUN
dest="outputs/finals/benchmarks/$POSE_RUN"
mkdir -p "$dest"
stage() {
    local name="$1"
    shift
    "${AIDA_PY:-python}" -u "$@" 2>&1 | tee -a "$dest/$name.log"
}
if [[ ! -s "$dest/aug.npy" ]]; then stage prep scripts/warp_data.py; fi
for task in T1 T2; do stage "$task" scripts/warp_train.py "$task"; done
stage predictions scripts/warp_predict.py
stage score scripts/warp_score.py
stage edges scripts/warp_edges.py
stage tests -m pytest -q tests
stage report scripts/warp_report.py
stage cross scripts/warp_cross.py
