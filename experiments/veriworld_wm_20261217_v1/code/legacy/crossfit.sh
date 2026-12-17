#!/usr/bin/env bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
test "$GPU_FIRST" != "$GPU_SECOND"
: "$P"
gpu(){
    local num=$1
    shift
    for attempt in {1..10}; do
        if nvidia-smi -i "$num" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{if($1+0>500 || $2+0>3)exit 1}'; then break; fi
        if [ "$attempt" = 10 ]; then echo "GPU busy" >&2; return 1; fi
        sleep 3
    done
    CUDA_VISIBLE_DEVICES=$num "$P" -Bu crossfit.py "$@"
}
if [ "$#" = 0 ]; then
    gpu "$GPU_FIRST" CircuITS 0 1 2 >cv_part_a.log 2>&1 &
    a=$!
    gpu "$GPU_SECOND" CircuITS 3 4 -1 >cv_part_b.log 2>&1 &
    b=$!
    wait "$a"
    wait "$b"
elif [ "$1" != "--resume-gp" ]; then
    exit 2
fi
gpu "$GPU_FIRST" MTGP 0 1 2 >gp_part_a.log 2>&1 &
c=$!
gpu "$GPU_SECOND" MTGP 3 4 -1 >gp_part_b.log 2>&1 &
d=$!
wait "$c"
wait "$d"
"$P" -Bu crossfit.py combine
