#!/usr/bin/env bash
# Run inside the project ML environment. Previous benchmark caches are required.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TRANSFER_RUN="transfer_$(date -u +%Y%m%dT%H%M%SZ)_$$"
dir="outputs/finals/benchmarks/$TRANSFER_RUN"
mkdir -p "$dir/source"
cp scripts/transfer_*.py scripts/run_transfer_study.sh tests/test_transfer_lab.py "$dir/source/"
echo "Recording the study in $dir"
stage() {
    local label="$1"
    shift
    "${AIDA_PY:-python}" -u "$@" 2>&1 | tee "$dir/$label.log"
}
stage population scripts/transfer_data.py
stage tuples scripts/transfer_match.py --modes global tuples style drop full right erase erase_style
stage repeats scripts/transfer_match.py --modes global tuples drop full --seeds 137 2026
stage mouth scripts/transfer_match.py --modes lips mouth_only
stage unseen scripts/transfer_unseen.py
stage recognition scripts/transfer_recognition.py
stage windows scripts/transfer_spot.py prepare
stage spot scripts/transfer_spot.py fit
stage slots scripts/transfer_slots.py
stage slots_repeat scripts/transfer_slots.py --seed 137
stage text scripts/transfer_text.py
stage generation scripts/transfer_repeat.py
stage paths scripts/transfer_paths.py
stage controls scripts/transfer_controls.py
stage audit scripts/transfer_audit.py
stage results scripts/transfer_tables.py
