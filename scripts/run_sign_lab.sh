#!/usr/bin/env bash
# Uses local competition files and the preceding dec18 benchmark artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export AIDA_SIGN_LAB="translation_lab_$(date -u +%Y%m%dT%H%M%SZ)_$$"
dir="outputs/finals/benchmarks/$AIDA_SIGN_LAB"
mkdir -p "$dir/source"
cp scripts/sign_*.py scripts/finals_{alignment,encoder_sweep,benchmark}.py scripts/run_sign_lab.sh "$dir/source/"
echo "Writing experiments to $dir"
experiment() {
    local name="$1"
    shift
    "${AIDA_PY:-python}" -u "$@" 2>&1 | tee -a "$dir/$name.log"
}
experiment prep scripts/sign_lab.py
experiment translation scripts/sign_translate.py --splits fold0 fold1 retro fold2 fold3 fold4
experiment full_translation scripts/sign_translate.py --splits test --models gru_base gru_concepts tcn_concepts
experiment recognition scripts/sign_recognize.py
experiment recognition_repeats scripts/sign_recognize.py --models regional regional_class --seeds 42 137
experiment retrieve scripts/sign_retrieve.py
experiment segments scripts/sign_segments.py
experiment rerank scripts/sign_rerank.py
experiment groups scripts/sign_group_check.py
experiment group_decoder scripts/sign_group_decode.py
experiment relative scripts/sign_relative.py
experiment agreement scripts/sign_agreement.py
experiment finalize scripts/sign_finalize.py
experiment report scripts/sign_report.py
