# VeriWorld frozen BHB experiments

The [report](实验报告.md) covers reader and selector ablations, a half-budget diagnostic, and three external BHB-adapted world models plus a compact internal comparator. The frozen primary selector is the previous `moments_no_gp` under the display name VeriWorld. The GP and the observed future BHB collection time are excluded. This is exploratory secondary analysis of an existing cohort. The reader and selector were developed using previous results from these patients.

## Public audit

Use `python -B audit.py` from this directory with Python 3.10 or later. The audit verifies manifests, file checksums, fold and budget arithmetic, paired point comparisons, common controls and the independent half-budget decomposition. It cannot re-create patient resamples or retrain models from aggregate files.

## Restricted reproduction

Use the previous [blind joint reader](../veriworld_p0_20261218_v2/BUILD.md) and [no-GP analysis](../veriworld_nogp_20261218_v1/BUILD.md) in an authorized private environment. Retain the full set of original private sibling working directories. This includes the 25 excluded-fold reader packs in `veriworld_p0_20261218_v2/blind/large_PRIVATE`, selector packs in `veriworld_nogp_20261218_v1/packs_PRIVATE`, five files under `follow_PRIVATE` and matching manifests. Also keep the trusted original BHB input, the R2 `world.py` and `evaluate.py` in `veriworld_20261216_r2`, and the previously prepared CircuITS and related sources in `veriworld_wm_20261217_v1/legacy`. Use only trusted private serialized files. The PyTorch 2.5.1 / CUDA 12.4 environment, selected EHR-WM and Health-WM source packages and dependencies must be available as in the earlier compact model comparison.

Create a new private sibling working directory with these Python files only. Keep LF endings. Select an allocated CUDA device. The following is the serial equivalent of the jobs. The freeze step intentionally refuses to overwrite its manifest.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONDONTWRITEBYTECODE=1
python -Bu freeze.py
python -Bu ablate.py
python -Bu half.py
for kind in EHR Health CircuITS VW
do
    PYTHONPATH="${EHR_ROOT}:${HEALTH_ROOT}:../veriworld_wm_20261217_v1/deps" python -Bu wm_fit.py "$kind"
done
python -Bu world_compare.py
python -B audit.py
```

Run the last comparison in a separate Python process. The compact models use the older R2 simulation implementation. The comparison imports the previous blind evaluator of the same module name. With multiple GPUs, assign disjoint model or task IDs to workers. A run of `wm_fit.py CircuITS 8 9 10 11` covers just those four IDs. Single-fold exclusions are 0–4 and pairs in lexicographic order are 5–14. Each coordinate uses seeds 1204, 4921 and 7351. Keep private tensors, logs and any downloaded dependencies out of the public results.

## Comparisons and limits

* `results/freeze.json` commits to the original ranks, five patient folds, four budgets and the seven main ablation comparisons. The full selector and four previously computed references match the earlier held-out scores to the tie resolution of 1e-12. The reference is fixed even if another strategy wins at a particular budget.
* In `results/ablation`, reader controls are inference-time interventions on a frozen model. Each single switch holds the others unchanged. The all-off reconstruction is checked against the hidden predictive distribution. The value estimator and selector controls refit the affected regressions from within-training predictions. The no-simulation arm uses only historical and analytic marginal features without realized displacement. The fixed inner coefficient maximizes average training utility on a five-value grid with additional patient splits inside each excluded reader block.
* `results/half` assesses two-part sign and magnitude regressions and a fixed half-and-half blend. These are post-hoc diagnostics. Their scores never replace the primary ranking. The switch analysis includes fractional boundary weights. Conditional quantities use the resamples with nonzero denominators. The 40% to 60% band is a diagnostic of proximity to the median rank.
* `results/world` compares report selection using one held-fixed forecasting reader. The EHR-WM and Health-WM adapters use the compact four-state output head with 16 training epochs. CircuITS retains its original distributional head and 24 epochs. It queries the panel at collection time while the compact adapters receive collection and release coordinates. The real BHB query time is zeroed in all fits and scores. Original protocols retain distinct simulation schemes, model architectures and pretraining histories. Only common patients, blinded timing, folds, budgets, ranking evaluation and shared-reader scoring are enforced. This comparison does not establish independent end-to-end forecast superiority.
* `_raw` uses only native simulated value. `_calibrated` applies the identical history and analytic covariates plus the selected native value, using shared-reader displacement and realized gain labels inside training folds. `V_only_calibrated` is the matching VeriWorld comparator with its MI and confidence covariates removed. Full VeriWorld keeps those covariates. `CompactVW` identifies a smaller internal backbone.
* In the gain tables `patient` uses equal patient weights for both quota and evaluation. `matched` allocates by window and scores by patient at the induced patient mass. `window` uses window weights for both. Each patient has equal draws and each draw equal windows within the patient scheme. Budgets are enforced separately in each outer fold. The 4,000 bootstrap samples resample patients inside folds, with new allocation thresholds and fixed fitted scores. Positive differences favor the first comparator in paired tables. Reader differences use control CRPS minus full CRPS. Calibration differences use control MSE minus main MSE. Simultaneous one-sided 95% bounds use a centered standardized bootstrap maximum across each indicated family. The four-budget means form a separate family from the individual budget contrasts. These checks do not correct for earlier model development.
