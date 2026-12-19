#!/usr/bin/env bash
# Existing finals checkpoints and the run_finals_dual.sh caches are prerequisites.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
run="$(date -u +%Y%m%dT%H%M%SZ)-$$"
folder="outputs/finals/benchmarks/$run"
mkdir -p "$folder/source"
cp scripts/finals_{benchmark,benchmark_audit,encoder_sweep,translation_sweep,replicate}.py "$folder/source/"
echo "Logging locally in $folder"
run_stage() {
    local stage="$1"
    shift
    "${AIDA_PY:-python}" -u "$@" --run "$run" 2>&1 | tee -a "$folder/$stage.log"
}
run_stage checkpoints scripts/finals_benchmark.py checkpoints
run_stage encoders scripts/finals_benchmark.py encoders --steps 450
run_stage replicate scripts/finals_replicate.py
run_stage translation scripts/finals_translation_sweep.py
run_stage audit scripts/finals_benchmark_audit.py
