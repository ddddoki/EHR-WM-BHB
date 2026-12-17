set -eu
umask 077
g=$1; shift
export CUDA_VISIBLE_DEVICES=$g
nvidia-smi -i "$g" --query-gpu=timestamp,index,memory.free,utilization.gpu --format=csv -l 10 > "gpu$g.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
date
nice -n 12 "$PY" -u oof.py "$@"
date
touch "oof$g.done"
