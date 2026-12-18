#!/usr/bin/env bash
# Run from any working directory. Rerun after an interruption to reuse completed stages.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin="${AIDA_PY:-$HOME/miniconda3/envs/mlai_env/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    printf 'Could not execute %s. Set AIDA_PY to the mlai_env Python executable.\n' "$python_bin" >&2
    exit 1
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" scripts/run_finals_overnight.py --plan
run_dir=outputs/finals/overnight
mkdir -p "$run_dir"
log="$run_dir/run.log"
nohup "$python_bin" -u scripts/run_finals_overnight.py >> "$log" 2>&1 </dev/null &
printf 'Started finals runner PID %d. Follow progress with: tail -f %s\n' "$!" "$log"
