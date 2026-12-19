#!/usr/bin/env bash
# Requires existing final-public data, semifinal, and the earlier local study outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset DEEP_RUN
export POSE_RUN="pose_$(date -u +%Y%m%dT%H%M%SZ)_$$"
dir="outputs/finals/benchmarks/$POSE_RUN"
test -s outputs/finals/benchmarks/deep_study/submission_density.csv
mkdir -p "$dir/source"
cp scripts/pose_protocol.md "$dir/PROTOCOL.md"
cp scripts/pose_*.py scripts/run_pose_study.sh tests/test_pose_study.py "$dir/source/"
echo "Saving local results in $dir"
stage() {
    local label="$1"
    shift
    "${AIDA_PY:-python}" -u "$@" 2>&1 | tee "$dir/$label.log"
}
stage raw scripts/pose_raw.py
stage views scripts/pose_views.py
stage duration scripts/pose_duration.py
for task in T1 T2; do
    stage "${task}_screen" scripts/pose_train.py "$task" screen
    stage "${task}_select" scripts/pose_eval.py "$task" screen
done
for task in T1 T2; do
    stage "${task}_fit" scripts/pose_train.py "$task" confirm
    stage "${task}_predict" scripts/pose_eval.py "$task" confirm
    stage "${task}_verify" scripts/pose_eval.py "$task" test
done
stage legacy scripts/pose_legacy.py
stage verifiers scripts/pose_verifiers.py
stage factors scripts/pose_factors.py
stage scores scripts/pose_score.py
stage export scripts/pose_export.py
stage tables scripts/pose_tables.py
stage tests -m pytest -q tests
