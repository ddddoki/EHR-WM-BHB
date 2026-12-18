#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
gpu=${1:?supply GPU index followed by marker task IDs}
shift
: "${1:?supply marker task IDs}"
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY="${PY:-$PWD/../../veriworld_p0_20261217_v1/env/bin/python}"
nvidia-smi -i "$gpu" --query-gpu=timestamp,index,memory.free,utilization.gpu --format=csv -l 10 > "marker_mt_gpu$gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
date
nice -n 12 "$PY" -u marker_mt.py "$@"
date
touch "marker_mt_gpu$gpu.done"

