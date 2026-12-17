# Reproduction

To redraw the figure from aggregate data, run `python code/plot.py` from this experiment's root with Matplotlib and NumPy.

For the full replay use an authorized, private GPU workspace. Copy the files in this code directory into a fresh run directory alongside the original veriworld_20261216_r2, veriworld_budget_adaptive_20261217_v1, veriworld_quarter_20261217_v1 and veriworld_mi_fusion_20261217_v1 runs with their original relative dependencies. These require the original private partitions, model weights, cached pre-read values, paired scores and the historical BHB control. This archive contains no individual records or checkpoint files. The BHB eligibility audit runs separately in the restricted environment.

From the private run directory with the original PyTorch/CUDA environment active, adjust the GPU numbers for local availability. The verification script expects the two log names below.

```bash
set -eu
umask 077
export PY="$(command -v python)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES=7 "$PY" prepare.py 7 28 9 24 &
p=$!
CUDA_VISIBLE_DEVICES=6 "$PY" prepare.py 27 8 29 4
wait "$p"
bash oof.sh 7 8 7 29 28 >oof7.log &
p=$!
bash oof.sh 6 4 24 9 27 >oof6.log
wait "$p"
bash adaptive.sh 6 >adaptive.log
"$PY" verify_replay.py
"$PY" plot.py
```

The published locks.json contains only the task entries of the local locked.json. verify_replay.py checks hashes and independently recomputes the point estimates. It does not re-estimate bootstrap intervals.
