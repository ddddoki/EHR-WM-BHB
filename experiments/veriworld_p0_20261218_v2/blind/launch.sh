#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
: "${1:?usage bash launch.sh fit|derive GPU_ID}"
export CUDA_VISIBLE_DEVICES="${2:?provide one GPU ID}"
if [[ -z "${VW_BASE:-}" ]]; then
    export VW_BASE="$(dirname "$PWD")"
    if [[ ! -d "$VW_BASE/veriworld_wm_20261217_v1" ]]; then
        export VW_BASE="$(dirname "$VW_BASE")"
    fi
fi
export PY="${PY:-$VW_BASE/veriworld_p0_20261217_v1/env/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LARGE_VIEWS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
case "$1" in
  fit) nice -n 12 "$PY" -u bigfit.py ;;
  derive)
    nice -n 12 "$PY" -u joint.py
    nice -n 12 "$PY" -u extra.py ;;
  *) echo 'usage bash launch.sh fit|derive GPU_ID' >&2; exit 2 ;;
esac
