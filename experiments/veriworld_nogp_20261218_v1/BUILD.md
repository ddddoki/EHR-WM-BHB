# Blind BHB valuation and gating without a Gaussian process

The four explorations are chronological. Each uses the same previously studied cohort and the same frozen readers. The second, third and fourth were designed after looking at the preceding aggregate outcomes. No new independent validation sample was acquired. Scores were locked before replay within each round. No GP fits, predictions or GP feature packs are used in these experiments.

## Check public results

Run `python -B audit.py` with Python 3.10+ from this directory. This checks the code and table hashes, the budgets, fold arithmetic, paired point differences, fold wins, shared baselines and summary win counts. The public files lack the information needed to resample patients or train the model.

## Reproduce in an authorized private environment

Use a fresh private working directory. Required siblings are [veriworld_p0_20261218_v2](../veriworld_p0_20261218_v2/BUILD.md) with the original 25 blind sparse reader packs under `blind/large_PRIVATE`, [veriworld_p02_blind_20261218_v1](../veriworld_p02_blind_20261218_v1/BUILD.md) with its simulation-only packs under `sim_PRIVATE` and the prior aggregate table `membership/gains.csv` for numeric regression tests, and the original authorized inputs under `veriworld_wm_20261217_v1` and `veriworld_nested_bhb_20261218_v1`. If simulation-only packs are missing, run the preceding experiment's `scenario.py` using its blind reader packs. The previous modules provide patient splitting, the frozen reader, simulation and evaluation utilities. Do not load untrusted serialized tensors.

Copy just the Python sources here into that fresh directory. Preserve LF line endings. Select an allocated CUDA device in the same PyTorch 2.5.1 / CUDA 12.4 environment as the original experiment. The first lock deliberately refuses to overwrite an existing manifest.

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="${GPU}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results
python -u prep.py
python -u seal.py
python -u evaluate.py
python -u follow.py
python -u replay3.py
python -u switches.py
python -u replay4.py
python -u guard_switches.py
python -B audit.py
```

Do not export the private inputs, packs, per-window scores, resamples or job logs. The main results directories are `results`, `followup`, `reliable` and `guard`. Two post-hoc decompositions use `diagnostic` and `guard_diagnostic`. The lock files include file integrity digests and aggregate configuration metadata. Serialization hashes can differ between runs. The paired regression checks compare 840 aggregate values on each run.

## Reading the CSV files

* `gains.csv` gives gain over random access under the same reader, mean policy CRPS, pointwise paired-resampling intervals and realized allocation. The mean row averages the four budget estimates within each replicate.
* `paired.csv` gives model minus control, fold wins/losses and the fraction of bootstrap differences above zero. This fraction is descriptive. Ties within 1e-12 count as neither wins nor losses.
* `folds.csv` contains fold-level gains. `deletion.csv`, where present, summarizes deletion of one evaluation patient at a time after fixing scores and recalculating the remaining fold quota.
* `summary.csv` and `simultaneous.csv` use the controls listed in each lock. A one-sided 95% simultaneous lower bound covers a single model's family of budget-by-control contrasts for a single allocation scheme. It does not adjust for choosing across models or rounds. The same numeric score can appear with different names when a control is shared.
* `patient` uses equal patient weights for allocation and scoring, with equal draws per patient and equal windows per draw. `matched` allocates by window count and scores by patient against random reading at the induced patient mass. `window` uses window weights for both. Fractional cutoffs ensure exact mass. The primary quota is per fold and is not an online stopping rule.
* `fixed` averages the four scores before ranking. `mean` in the third round retains the 50% reliability coefficients at every budget. `ungated` in that round is the previous linear gate with no history fallback, and `fixed_reliability` only freezes the reliability coefficient. `no_direction` removes signed correction while retaining the learned absolute-gain head. `stage1` substitutes simulated absolute gain too. Training-derived gate statistics can still use training labels. `direct` fits the same simulation covariates in one step. `no_sim` fits history and analytic marginal summaries without simulation or observed displacement. `neither` also freezes the gate.


* In the final round, `unprotected` is the agreement-weighted third-round policy. `linear` is the earlier simulation-only gate. The signed gain is the positive component minus the absolute loss component. In `switches.csv`, `positive` and `harm` are model-minus-control changes in these two components. A positive harm change means more loss. `swap` is the mass allocated by the model above the control, expressed as a fraction of all patient-weighted windows.
