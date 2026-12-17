# Quarter-budget replay

This is an exploratory ranking study. The original validation outcomes had already informed earlier work. Hyperparameters and coefficients were fitted using training cases, but the candidate families were explored sequentially after reviewing validation results. The highest validation estimate is subject to selection optimism. The named candidates are separate policies at all budgets.

## Inputs and environment

Rebuild the protected inputs in an authorized workspace. No patient-level files are provided. In a private sibling directory of the earlier experiments, stage the four scripts quarter.py, budget_fit.py, alignment.py and sensitivity.py. Use the previous repository snapshot fa3ecb5f1d43c6eb41315c6c6c78d8e1d657c026 for the dependencies. Assumed sibling paths are the experiment names with their private artifacts and Python sources directly inside.

- veriworld_20261216_r1 supplies train_align and outer_locked arrays.
- veriworld_20261216_r2 supplies world.py and evaluate.py for compact predictions.
- veriworld_20261216_r3 supplies train_PRIVATE.pt with OOF D, V and realized gains.
- veriworld_wm_20261217_v1 provides the original and compact benchmark artifacts, inputs, three compact checkpoints, preread predictions and legacy scores.
- veriworld_mi_fusion_20261217_v1 provides fusion.py for weighted ranks, CUDA patient resampling and fractional budget allocation, plus training-only MI from train_mi.py.

Use Python 3.11, PyTorch 2.5.1 with CUDA 12.4 and NumPy 2.0.2. The recorded jobs used NVIDIA L20 GPUs. Set umask 077, OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to one and choose a free CUDA_VISIBLE_DEVICES index. Use each locally printed SHA-256 to lock the respective JSON before evaluating. Stored parameter files in results/ can also be copied into a fresh working directory for frozen replay. No outcome labels are used to rank validation windows.

```sh
python quarter.py fit
python quarter.py outer <locked.json-SHA256>
python budget_fit.py fit
python budget_fit.py eval <budget_fit.json-SHA256>
python alignment.py fit
python alignment.py compact
python alignment.py eval <alignment_fit.json-SHA256>
python sensitivity.py <alignment_fit.json-SHA256>
```

## Models and tables

All comparisons use fixed hidden and revealed forecasts within a reader. The weighted policy gain is the sum of w_i (a_i − b) Δ_i, for fractional allocation a_i, budget b and recorded score improvement Δ_i. All intervals use 4,000 paired resamples of patients with replacement, redoing batch ranks, ties and allocations. They condition on the fitted parameters. The 20/25/30 mean is a three-point average. LOO columns count the signs of leave-one-patient-out point differences, using tolerance 1e−10. No adjustment for multiple comparisons is applied.

- comparison.csv uses the archived original reader. IQR is its prior interquartile range, historically keyed SD. mix10 through mix75 indicate the percentage of V in a V/IQR weighted midrank combination. A_then_B first shortlists the upper half by A with ties and orders each group by B. product is V times IQR. spread_MI multiplies IQR and MI. consensus takes the smaller of the V and IQR ranks. three_ranks uses weights 1/4, 1/4 and 1/2 for V, MI and IQR. residual models regress Δ − V. Historical names include EHR for EHR-WM, Health for Health-WM, ACTMED for the proxy, EIG-Cost for the maximum version and EIG_joint for joint. MTGP_prior and MTGP reproduce the older cached and refitted control, with equal point estimates. They do not constitute independent results.
- training.csv compares the initial rules using the bootstrap mean of the 20/25/30 training gains minus half the bootstrap SD of that average. The task-level winner was IQR, then mix10 among combinations. locked.json also records coefficients of the initial regression controls. leave_one_out.csv covers the original comparison.
- budget_aware.csv uses training-reference ranks and a smooth fractional gate. At each of three budgets, solve for a sigmoid threshold by bisection and differentiate the constrained reward with the implicit threshold gradient. Estimate six linear adjustments to the training-reference prior with feature counts 4 or 12, penalties .02, .10 or .50, Adam learning rate .012, temperature .065 and 90 steps. Use the existing 10 training patient groups for internal predictions. core02 was the training choice. The prior row uses fixed training-reference percentiles, unlike mix10, which recalculates ranks within each evaluation batch.
- alignment.csv gives four nested feature sets. The split estimator uses the identity Δ = 2C − D with C = (Δ + D)/2. Fit separate ridge corrections to C − V and D − V. For squared CDF error, C is the inner product of the forecast change and the discrepancy between the observed step function and the original CDF. The one-component ablation instead learns Δ − V directly. Each target has its own training-fold MSE-selected penalty. See alignment_fit.json for feature names and fitted coefficients. The diagnostic column directional_residual represents the policy difference for Δ − D, not the inner product C itself.
- sensitivity.csv fixes history_split after inspecting the original validation estimates. It checks the higher precision archived V, lower precision MI, and compact reader. The compact run reconstructs pre-read quantities from the three original compact checkpoints, checks the IQR against its archive and transfers the original coefficients with no new tuning. compact.csv provides additional matched comparisons. It is the same validation sample, not external validation.
- Run python ../code/plot_quarter.py with Matplotlib and python ../code/verify.py in results/. The latter also compares to historical public estimates if present. All plots use aggregate data only.

The raw data, per-person predictions and checkpoints remain in the authorized workspace. These experiments restrict information access in retrospective replay and do not change clinical treatment.
