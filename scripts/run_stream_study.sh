#!/usr/bin/env bash
# Needs the two competition folders and the previous translation_lab geometry and reference CSV.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export STREAM_RUN="stream_$(date -u +%Y%m%dT%H%M%SZ)_$$"
dir="outputs/finals/benchmarks/$STREAM_RUN"
mkdir -p "$dir/source"
cp scripts/stream_*.py scripts/train_stream_lab.py scripts/stream_repeat.sh scripts/stream_speed.sh scripts/run_stream_study.sh tests/test_stream_lab.py "$dir/source/"
echo "Saving results to $dir"
stage() {
    local name="$1"
    shift
    "${AIDA_PY:-python}" -u "$@" 2>&1 | tee -a "$dir/$name.log"
}
stage prepare scripts/stream_data.py
stage train scripts/train_stream_lab.py --resume --splits fold0 fold1 retro fold2 fold3 fold4
bash scripts/stream_repeat.sh 2>&1 | tee -a "$dir/repeat.log"
stage weighted scripts/train_stream_lab.py --resume --arms weighted weighted_speed --splits test
stage augmentation_repeat scripts/train_stream_lab.py --resume --arms speed occlusion splice --seeds 137 --splits fold0 fold1 retro fold2 fold3 fold4 test
bash scripts/stream_speed.sh 2>&1 | tee -a "$dir/speed.log"
stage search scripts/stream_search.py
stage decode scripts/stream_decode.py
stage evaluate scripts/stream_evaluate.py
stage diagnostics scripts/stream_diagnostics.py
stage order scripts/stream_order.py
