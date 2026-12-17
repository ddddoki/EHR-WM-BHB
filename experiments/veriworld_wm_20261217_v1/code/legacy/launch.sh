#!/usr/bin/env bash
# Run in a fresh private directory with prepared train, outer and outcome arrays.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
test "$GPU_CIRCUITS" != "$GPU_OTHERS"
P=python
export PYTHONPATH="$CIRCUITS_DIR:$NCDSSM_DIR/src"
"$P" -c "import isolated,circfit,circuit_law;from src.circuits.circuits import CircuITS"
gpu(){
    local num=$1
    shift
    nvidia-smi -i "$num" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{if($1+0>500 || $2+0>3)exit 1}'
    CUDA_VISIBLE_DEVICES=$num "$P" -Bu run.py "$@"
}
gpu "$GPU_CIRCUITS" CircuITS >circuits.log 2>&1 &
a=$!
gpu "$GPU_OTHERS" MTGP GRU-D >simple.log 2>&1 &
b=$!
wait "$a"
wait "$b"
"$P" -Bu run.py combine
echo combined
gpu "$GPU_OTHERS" NCDSSM-NL >ncd.log 2>&1
echo complete
