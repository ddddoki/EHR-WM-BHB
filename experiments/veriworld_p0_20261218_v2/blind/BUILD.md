# Nested BHB replay with unknown target collection time

This training sidecar estimates the effect of withholding the realized BHB collection time on the existing retrospective cohort. It retains the original endpoint, eligibility criteria, episode weights, patient partitions and panel timing. Selection into a cohort with an observed future BHB is still retrospective. These data do not establish prospective coverage or independent external validity.

## What changes

- At input, nested.py and large.py construct a new query with only panel draw and release times copied from the archive. All P, A and B query column zero values become zero. The joint reader uses a literal zero target coordinate in the BHB marginal head and in panel-to-target covariance decay. This applies to A, B, the frozen anchor, rehearsal and held-out evaluation. It sees no held-out panel measurements in the forward pass.
- The four non-BHB prediction times used for auxiliary P training remain part of that in-fold training objective. The P encoder sees only its masked history. Cohort draw identifiers support grouped splitting and checks. They do not enter inference. Historical sample group and draw indices are local to the visible events.
- MTGP uses zero for every BHB query, including fitting examples with and without the panel and analytical evaluation. Revealed training examples still use the release time. The analytical query still uses panel collection time. Both models therefore treat the target as a fixed coordinate earlier than the panel. The resulting time separation depends on the panel time alone. Zero encodes an ablation and has no clinical interpretation as the actual target draw.
- The cache feature ell is a zero placeholder. ta remains panel release time in hours. The blind selector must discard ell and all horizon-derived quantities. In particular, never reconstruct lag, end, freshness, prop, or the horizon-dependent bridge features with zero substituted for the horizon. The previous experiment's ranking and gate files have no place in this replay.
- Inner out-of-fold rows alone carry realized gains and the realized displacement A. The outer score caches contain simulation outputs, model parameters, split indices and no realized gains or A. Opening the final outer outcomes for scoring is the separate evaluator's responsibility.

## Fixed protocol

Use the original 132 patients, 194 windows and 135 distinct BHB draws. Fold seed 20261217 fixes five groups. Ten paired exclusions plus five single exclusions each use seeds 1204, 4921, 7351 for both reader and GP. Every held-out patient is excluded from all training stages of its fold. The 488 auxiliary patients remain available to the original P/A/B procedure. One stochastic view per example is used. Reader width 224, four layers, 2,505,094 parameters. P/A/B stages have 10/14/22 epochs and batches of 128/96/96. GP uses 8 epochs and batch 16. The quantile bridge, conditional weighting, 96-point integration, 512 Sobol samples, four 1,024-sample MI sequences and 160 quadrature nodes on each side of the realized response match the nested reader.

## Environment and files

Run only in an authorized, fresh private working directory with one visible BF16-capable CUDA GPU per process. Use the former study's Python environment. The original GPU runs used PyTorch 2.5.1 and CUDA 12.4. Set VW_BASE to the experiments parent, or place this folder at its expected location under veriworld_p0_20261218_v2. The imported helpers and three immutable arrays belong in their original directories under VW_BASE.

- veriworld_nested_bhb_20261218_v1 contains full_PRIVATE.npz and density_PRIVATE.npy.
- veriworld_wm_20261217_v1 contains input_PRIVATE.npz.
- veriworld_budget_adaptive_20261217_v1 contains train.py and selector.py.
- veriworld_quarter_20261217_v1 contains quarter.py and veriworld_mi_fusion_20261217_v1 contains fusion.py.

The scripts assert input digests. Only load trusted locally generated Torch caches. Use the exact same sources during precaching and evaluation. The optional GP cache verifies the source digests, seed list, exclusion set and ordered split indices. All output caches are private. Never add them to a shared archive.

## Commands

Run from this directory. The first command checks target masking, the actual data-preparation functions and inference on artificial CPU inputs. It does not require any study files and does not fit a model.

```bash
python -B check_blind.py
bash launch.sh fit 0
bash launch.sh derive 0
```

More than one fit worker may share a new run directory on separate GPUs. Workers atomically claim a seed and exclusion set and write complete results by rename. Wait for all 45 fits before starting the serial derive command. Existing completed fits are reused on restart. A stale lock after a killed process must be investigated before resuming.

For parallel execution, the following example uses three GPU IDs as placeholders. It replaces the serial commands. Set VW_BASE and PY to match the private host. The GP worker and the joint-law worker can run alongside reader fits. Start exactly one GP worker and one joint-law worker. Do not simultaneously invoke the serial derive command.

```bash
set -euo pipefail
umask 077
export VW_BASE="$(cd ../.. && pwd)"
export PY="$VW_BASE/veriworld_p0_20261217_v1/env/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
bash launch.sh fit 0 >fit0.log 2>&1 &
reader=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -u gp_precache.py >gp.log 2>&1 &
gp=$!
CUDA_VISIBLE_DEVICES=2 "$PY" -u joint_stream.py --extra >stream.log 2>&1 &
stream=$!
wait "$reader"
wait "$gp"
wait "$stream"
```

The streaming worker processes ready three-seed sets and uses idle gaps to add GP scores and disagreement estimates. It reports a timeout after two hours without progress, adjustable via --timeout in seconds. Without --extra, run extra_fast.py on a single GPU after completing both GP and joint steps. Both paths yield 45 fullfit_PRIVATE files, 25 large_PRIVATE packs and 25 work_PRIVATE packs. The separate GP path also builds 15 gp_PRIVATE files. The boolean blind_target is true in every pack.

PyTorch allocator limits are 12% of device memory for the fit worker, 10% for joint or joint_stream, and 5.5% for standalone GP or extra. These are caps, separate from CUDA context overhead. The previous aggregate archives did not provide measured epoch durations or peak usage. Use large_fit log entries for first and cumulative final epoch times and finished, processed or mt_finished entries for peak allocated MiB.
