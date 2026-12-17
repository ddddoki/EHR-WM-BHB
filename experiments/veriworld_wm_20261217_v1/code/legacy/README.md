# BHB baseline refits and patient-blocked cross-fitting

This release covers the original task B forecasting protocols in the 2026-12-17 run. The result files contain only aggregate statistics. The original outer cohort has been examined in earlier research and provides exploratory validation.

## Original outer protocol

- All models used the archived training protocol of 124 patients, 213 windows and 279 history views. When a past BHB assay was visible the protocol included a retained and a masked history. The GRU-D, MTGP and NCDSSM-NL fits appended a revealed copy of every blind history. All models used the same 47 naturally missing outer windows from 30 patients and 31 draws. No development windows entered a fit or a reported estimate.
- GRU-D, MTGP and NCDSSM-NL each used seed 1204 and eight epochs. CircuITS used seeds 1204, 4921 and 7351 and 24 epochs each. We retained the original architecture, weighting and likelihood for each model. The separate compact world-model comparison has its own training protocol.
- The forecast table reports CRPS in mmol/L, with equal weight per patient, then per target specimen within each patient and per window within each specimen. Each model supplies its own hidden and revealed forecasts. Gain is hidden minus revealed CRPS, and percent is 100 times gain divided by hidden CRPS. We averaged CircuITS scores across fitted seeds. The audit table compares the three scores with the corresponding archived outer estimates in bhb_against_anchor_20261205. Its maximum discrepancy is the largest absolute difference in hidden CRPS, revealed CRPS and gain. The archived hidden score is the sum of the archived revealed score and paired gain.
- For the separate policy evaluation, MTGP and CircuITS supply scores in the original R1 outer order. MTGP uses the analytic reduction in expected CRPS under its joint lognormal BHB and Gaussian panel model. CircuITS averages the squared conditional CDF change over 8,192 Sobol panels per seed, integrates over BHB and averages across seeds. Both query the panel collection time and BHB collection time. Larger scores receive higher priority. The scoring routines ingest hidden histories and scheduled times, and save rankings before opening recorded panels or outcomes. The shared-reader analysis then applies those rankings to the same paired VeriWorld gains.
- The data assembly checks the patient split, window identity, event ordering, draw counts, patient weights and agreement with R1. All arrays, models and individual output files must remain in the authorized research environment.

The largest absolute differences between refitted and archived scores were below 0.00000004 mmol/L for GRU-D, MTGP and CircuITS. NCDSSM-NL differed by up to 0.00014403 mmol/L, exceeding the 0.00001 numerical agreement threshold in audit.csv. Its refitted hidden and revealed CRPS were 1.27026510 and 1.14384882 mmol/L, and we report these new estimates. The cause of the small training difference was not isolated.

## Matched protocols

We additionally fit CircuITS and MTGP with seeds 1204, 4921 and 7351 on the same naturally missing BHB windows used for the compact models. These fits use the parent archive's input order. The first 47 rows cover the original 30 outer patients and the next 147 cover the 102 eligible training patients. In the matched outer fit we trained only on the last 147 rows. For five-fold cross-fitting we assigned all 194 windows from the 132 patients to the parent patient blocks. The five held-out blocks contain 37, 38, 38, 37 and 44 windows. Every row has one held-out prediction. No readout or pretraining weights were transferred from the original fit. The five-fold analysis reuses existing patients and is internal validation.

- Each example uses the same 48-event history cap and query times as its compact counterpart. CircuITS fits the joint panel and outcome likelihood. MTGP fits the original blind and revealed views of each training example. Each fit uses equal patient weight followed by equal draws and equal windows. All scales were estimated anew using only training records in that split. History statistics were fit on observed training events, and log BHB statistics on training outcomes. CircuITS refits its inverse-softplus outcome transform using weighted training values.
- Within each held-out block the script verifies patient and draw disjointness, matching indices, exclusive training access to outcome and panel labels during fitting, and finite value estimates. It stores each model's average pre-disclosure value across seeds before scoring its own paired forecasts. The saved values are ordered by the parent row indices. Only the paired policy analysis uses common-reader gains.
- The separate cv_forecasts.csv gives each model's own scores by averaging CRPS over its seeds, then averaging within patients. The parent compact-model results score a pooled predictive distribution. These summaries use different seed aggregation conventions. They answer a different question from the comparison of report rankings under a common forecaster.

## Versions

- NVIDIA L20, Python 3.11.16, PyTorch 2.5.1 with CUDA 12.4, NumPy 2.0.2, SciPy 1.14.1 and torchdiffeq 0.2.5.
- CircuITS source from [kloetergensc/CircuITS-for-IMTS](https://github.com/kloetergensc/CircuITS-for-IMTS/tree/1cc6af4a29c47d9d7fe1627152405d771d33df53). The private runtime omitted an unused Matplotlib import. Install Matplotlib when using the unmodified upstream source.
- NCDSSM-NL source from [clear-nus/NCDSSM](https://github.com/clear-nus/NCDSSM/tree/7212bba9616d81c948f507eef9eb1f7d5cf1954e).
- The local BHB model adapters were isolated from the archived bhb_five_20261204, bhb_sparse_six_20261130_v1, bhb_circuits_eddi_20261204, bhb_sparse_routing5_20261204 and bhb_fixed_risk_five_20261204 experiments. Original third-party libraries must be obtained separately.

## Restricted rerun

Use the supplied code in a fresh private directory, with a Python 3.11 environment and both pinned source trees. The portable launcher requires two idle CUDA devices, checks occupancy and performs a CUDA forward and gradient probe before each fit.

1. Run `sha256sum -c SHA256SUMS`. Set `umask 077` and run `python prepare.py "$PRIVATE_ARCHIVE"` with the original restricted project cache as the argument. Only trusted project archives may be used because the original containers use pickle. The data assembly writes separate training, hidden outer and outer measurement files. Each includes only the necessary relative times, ordinal grouping indices and numerical arrays.
2. Set `CIRCUITS_DIR` and `NCDSSM_DIR` to the roots of the two upstream checkouts. Export the chosen device indices as `GPU_CIRCUITS` and `GPU_OTHERS`. Run `bash launch.sh`. The compact launch script expects fresh output paths and leaves the log from each job in the working directory.
3. The per-model JSON files contain the aggregate hidden and revealed CRPS, gain, percent, runtime, hardware details and gradient check. For the separate paired policy evaluation, the private scores archive contains 47 values for each of MTGP and CircuITS in R1 order. Keep all checkpoints, per-window values and input files private.

4. For cross-fitting, place these scripts in a legacy subdirectory of the restricted parent experiment. The parent data and model files must first have been prepared by the parent assembly and fitting scripts. Export P as the path to the Python interpreter, set PYTHONPATH to include the upstream CircuITS repository and NCDSSM src, and set GPU_FIRST and GPU_SECOND to the indices of idle GPUs. Run bash crossfit.sh. The data-dependent private rankings remain in this directory. The parent comparison script uses them by row index.

Only project code, documentation, three aggregate CSV files and checksums are included in this distribution.
