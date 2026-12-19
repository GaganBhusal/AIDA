#!/usr/bin/env bash
# Requires the local semifinal, finals, alignment, translation_lab and transfer_lab artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export DEEP_RUN="deep_$(date -u +%Y%m%dT%H%M%SZ)_$$"
dir="outputs/finals/benchmarks/$DEEP_RUN"
mkdir -p "$dir/source"
cp scripts/deep_protocol.md "$dir/PROTOCOL.md"
cp scripts/deep_spelling_plan.md "$dir/spelling_plan.md"
cp scripts/deep_*.py scripts/run_deep_study.sh tests/test_deep_study.py "$dir/source/"
echo "Recording the study in $dir"
stage() {
    local label="$1"
    shift
    "${AIDA_PY:-python}" -u "$@" 2>&1 | tee "$dir/$label.log"
}
test -s outputs/finals/benchmarks/transfer_lab/submission_ordered.csv
stage features scripts/deep_data.py
stage length scripts/deep_length.py
stage recognition_screen scripts/deep_rec.py
stage recognition_choice scripts/deep_lock.py T2
stage recognition_confirm scripts/deep_rec.py --modes "$(tail -1 "$dir/recognition_choice.log")" \
    --splits fold{0..4} retro test novel{0..4} --seeds 943 287
stage translation_screen scripts/deep_text.py
stage translation_choice scripts/deep_lock.py T1
stage translation_confirm scripts/deep_text.py --modes "$(tail -1 "$dir/translation_choice.log")" \
    --splits fold{0..4} retro test group{0..4} --seeds 943 287
stage strict_translation scripts/deep_strict.py
stage strict_recognition scripts/deep_strict.py recognition
stage translation_results scripts/deep_decode.py
stage controls scripts/deep_controls.py
stage spelling scripts/deep_char.py
stage density scripts/deep_density.py
stage stress scripts/deep_stress.py
stage paired_results scripts/deep_compare.py
stage novel scripts/deep_compare.py novel
stage export scripts/deep_export.py
stage tables scripts/deep_tables.py
stage verify scripts/deep_verify.py
stage portability scripts/deep_portability.py
