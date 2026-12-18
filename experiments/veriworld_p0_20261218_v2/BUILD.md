# VeriWorld P0 replay

See [the aggregate report](实验报告.md). This directory contains source code, aggregate scores, cache digests and fitted gate summaries. It excludes patient events, patient predictions, individual rankings, private caches, model checkpoints and host logs.

## Local checks

Run from this directory with Python 3.10 or later. The aggregate audits and report use only the standard library.

```sh
python -B ablate/audit_ablation.py ablate/both --window ablate/window_both
python -B audit_markers.py
python -B summarize.py
```

Synthetic checks with NumPy and PyTorch are available in blind/check_blind.py, ablate/test_synthetic.py and markers/check_marker_mt.py. The window sensitivity checks the original policy digests and recreates its patient-weighted results before changing the quota. The marker audit checks the archived hashes, simplex weights, patient counts, policy contrasts, CRPS levels and four-budget means.

## Restricted reproduction

Use the original authorized environment and a fresh private directory with this same layout. Place previous restricted runs in sibling directories matching their experiment names. Preserve the working layouts of veriworld_nested_bhb_20261218_v1, veriworld_nested_upgrade_20261218_v1, veriworld_budget_mechanism_20261218_v1 and veriworld_p0_expand_20261218_v1 and their earlier dependencies. The archive layout for previous experiments may put sources in code/ and CSVs in results/. The runnable working folders have those files at the paths used by the original scripts. All outcomes for cohort eligibility and final scores remain retrospective. No evaluation outcome is needed for the pre-read ranking of a held-out patient.

Use [the BHB training instructions](blind/BUILD.md). For this run two fit workers shared the exclusive locks, and one GP worker and one streaming worker processed their outputs. Three seeds were used throughout. With an available CUDA device and the same Python environment, run the following after fit and streaming are complete. Set GPU to the assigned device. The commands within each block run sequentially.

```sh
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${GPU}"
(cd blind && python -u ../ablate/run_ablation.py --mode both && python -u ../ablate/window_sensitivity.py --mode both)
(cd markers && python -u recover.py 4 8 9 24 7 28 29 27 && python -u marker_mt.py 4 8 9 24 27 7 28 29 && python -u transfer_eval.py)
```

The original marker cache has reader predictions for three training folds, with one row per patient per task. Recover.py refits the three seeds in each fold to recover ensemble dispersion, conditional variance and disagreement. It uses frozen test checkpoints, the original test feature batch size of 384 and the original training fold feature batch size of 48. A first pass at 48 on the test set triggered the agreement check for task 24. Repeating with the archived batch size reproduced the checks. The recovered summaries use each marker's own native lognormal mixture. Conditional disagreement equals the posterior-weighted within-member expected minimum minus the mixture expected minimum, averaged over two sets of 256 simulated panels. This is the integrated conditional variance of member CDFs on the native scale.

Marker GP fitting used the three original training folds plus a final fit on all training patients, three seeds and eight epochs. Task 4 used batch 16 and the others used batch 256. The two workers ran tasks 4, 8, 9, 24, 27 and 7, 28, 29 respectively. Marker transfer uses the BHB four-expert gate unchanged with the marker-specific compact reader and known target draw time. All task scores are locked before evaluation. This tests transfer of a selection procedure, with no claim of external validation or zero-shot reuse of fitted BHB weights.

The machine had other GPU workloads. During the two BHB fits, device-level utilization averaged 93.5% and 91.8% in 10-second samples after logging started. During the marker GP fits, the two devices averaged 98.9% and 98.7%. The devices used by these jobs retained at least 10.9 GiB of free memory at the sampled times. These values include other jobs. The largest observed tensor allocation for a single reader worker was 562 MiB, excluding CUDA context overhead. All runs used L20 GPUs with PyTorch 2.5.1 and CUDA 12.4.

