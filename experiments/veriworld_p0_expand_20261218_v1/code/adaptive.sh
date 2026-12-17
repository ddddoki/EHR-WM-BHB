set -eu
umask 077
export CUDA_VISIBLE_DEVICES=$1
nvidia-smi -i "$1" --query-gpu=timestamp,index,memory.free,utilization.gpu --format=csv -l 3 > gpu_replay.csv &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
date
nice -n 12 "$PY" -u adaptive.py
date
touch adaptive.done
