# Budget-dependent ranking of unread BHB reports

This archive contains exploratory replays using frozen predictions. The initial policy was locked after comparing models only on training patients. The support-based model and skip model were proposed after earlier validation feedback. The validation partition had also influenced earlier revisions. No model here has been tested on a fresh independent cohort.

## Single inference layer

Use selector.py with selector.json and NumPy. Supply a dictionary of aligned pre-read vectors and call score(inputs, budget) with one fractional budget between zero and one. The output combines an intercept and nine coefficients varying with the budget. Rank descending. The score does not include the subsequent BHB observation, the recorded panel, or the realized gain. It requires these outputs of the original frozen predictor:

- V, MI, iqr and med denote expected CRPS reduction, conditional mutual information, and the prior IQR and median on the original BHB scale.
- risk is prior probability above 3 mmol/L. Entropy is the mean state entropy of the three members. Use the lower-case key entropy.
- density counts distinct historical specimen times. ta is the panel delay in hours. ell is the remaining interval from panel availability to the target draw, in hours. Deployment requires addressing the availability of timing features.

The ranking layer was folded into one affine map. Its coefficient vector equals base + weight(b) times change. The weight is the strict survival function of the positive-gain effective support distribution on the training patient bootstrap, quantized to a grid of 0.001. Equal patient weights are split equally among draws and then among windows. At each budget, fill the quota by descending score and split a tied boundary group proportionally. Budgets are alternative offline allocations. Sequential nesting is not constrained.

## Private rerun

Use an authorized research workspace with sibling private runs from repository snapshot cfd782b4580b644533abf028febb89246173045f. Place their Python sources and caches in the corresponding experiment directories. The scripts use veriworld_20261216_r1, veriworld_20261216_r2, veriworld_20261216_r3, veriworld_wm_20261217_v1, veriworld_mi_fusion_20261217_v1 and veriworld_quarter_20261217_v1. Copy the prior quarter experiment's locked.json from its results to the quarter run folder. See those runs for data preparation and checkpoints. No individual predictions or labels are distributed.

Use Python 3.11, PyTorch 2.5.1 with CUDA 12.4 and NumPy 2.0.2. Recorded devices were NVIDIA L20. Set umask 077, one thread each for OMP, MKL and OpenBLAS, and CUDA_VISIBLE_DEVICES to an available GPU. Run from an isolated directory beside the private runs. The scripts test CUDA availability, gradients, fractional allocation and mass conservation. Freeze each JSON and pass its hash to the next stage. Substitute the appropriate hash for each shell variable below. Set READER to frozen and then compact for each evaluation command.

```sh
python train.py
python evaluate_budget.py "$MODEL_SHA" "$READER"
python support.py fit "$MODEL_SHA"
python support.py eval "$SUPPORT_SHA" "$READER"
python audit.py "$SUPPORT_SHA"
python two_tail.py fit "$SUPPORT_SHA"
python two_tail.py eval "$TAIL_SHA" "$READER"
python selector.py
python check_export.py
```

## Comparisons

R3 uses a training ridge correction to V with penalty 10. History uses the eight-feature single residual with penalty 2. Aligned uses corrections to alignment and revision size from the quarter experiment. First-stage histories and predictions are frozen. All coefficients are estimated from 102 training patients with 147 out-of-fold windows.

The first experiment compares static and three-term continuous softmax gates over three signal sets, each with penalties 0.0003, 0.003 and 0.03, plus five smooth shrinkage functions with history share (1−b)ᵏ. The gates optimize a smoothed fractional quota at temperature 0.045 by differentiating through the threshold. Each held-out training patient group is omitted when fitting both the calibrators and the gate. The gate training features are themselves cross-fitted on the remaining groups. This internal procedure does not refit the original upstream models. Choose one candidate across budgets. Multiply each training gain by 0.25/[b(1−b)], subtract from the best training candidate at that budget, then minimize the mean of maximum and average regret. Report the best static model separately.

The support estimate p is the square of mean positive-part training gain divided by its second moment. Each conditional weight is the fraction of 4,000 patient resamples with p above b. The two-tail extension also estimates how often the frequency of harmful updates exceeds the skipped fraction and learns a V/MI skip blend from OOF avoided negative gain. Both were exploratory additions.

All gains are reductions in CRPS relative to random reading at the same budget for the same reader. The testing script computes paired patient intervals with 4,000 resamples. The paper comparator set matches the archived outer or matched tables. The prior comparator set adds the relevant historical leaders, including R3 and previous fusion rules. It is not an exhaustive literature review. The remax columns recalculate the comparator maximum in each resample. Pointwise intervals are unadjusted and cannot account for research choices made after seeing validation outcomes. The support refit sensitivity independently resamples training patients 4,000 times, recomputes the residual coefficients and estimates weights with 512 inner resamples per fit. It keeps upstream predictions and the identity of paper comparators fixed.

## Files

Unprefixed frozen and compact tables contain all first-round candidates. The support_ and tail_ tables report the two follow-ups. scores gives point estimates and intervals, tests gives paired differences, summary gives each policy's budget record, and nesting measures weight withdrawn as budgets increase. primary marks the focal policy within each run. The initially locked policy is shrink_1. The exported follow-up is support. The compact historical control set is a subset of earlier explorations and should be interpreted only as a transfer check.

Run python ../code/verify.py and python ../code/plot_budget.py from results/ to verify aggregates and reproduce the figure using Matplotlib. Public fitted configurations, rerun checks and SHA-256 hashes are included. No pipeline here changes care or estimates treatment effects.
