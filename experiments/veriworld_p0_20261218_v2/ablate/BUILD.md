# BHB selector ablations and equal-window sensitivity

These are retrospective checks on the same 132 patients and 194 windows. All comparisons use identical outer patient partitions and the same adjudicated outcomes. Eligibility still depends on observing a later BHB sample. Withholding its collection time cannot establish prospective coverage or independent replication.

## Public checks

The aggregate audit uses only the Python standard library. From this directory, point it to the downloaded main and sensitivity results. Omit the window argument if only the main analysis is available.

```bash
python -B audit_ablation.py both --window window_both
```

Run `python -B test_synthetic.py` for artificial CPU examples with PyTorch and NumPy. The tests check forbidden inputs, ablation invariance, quota conservation, patient multiplicities and score re-ranking. Add `--legacy-root ../..` in the original trusted source layout to compare raw known-time scores, gates and midranks against functions from the earlier studies. These tests use no patient files.

## Restricted replay

Use one visible CUDA GPU per process and the original study environment. Retain the private folders in their original locations. From this directory, the experiments parent is two levels up by default. Override with `--archive PATH` and `--blind PATH` if necessary. Use identical code and hardware for both main and sensitivity replay since the score checks are bitwise.

- `veriworld_wm_20261217_v1` contains the certified input array.
- `veriworld_nested_bhb_20261218_v1` contains the full training panel archive, history density and unchanged large reader caches.
- `veriworld_nested_upgrade_20261218_v1/work_PRIVATE` contains the original MTGP, disagreement and split information.
- `veriworld_budget_mechanism_20261218_v1` supplies the historical `mechanism.json`, `budgets.csv` and `summary.csv` for reproduction checks.
- The sibling `blind` directory supplies the shared CRPS calculation and, for the combined analysis, all new blind reader and GP caches. See its BUILD.md for training. Every blind pack must carry the marker `blind_target=True`. All original packs must lack this marker or carry false.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -u run_ablation.py --mode known
python -B -u window_sensitivity.py --mode known
python -B audit_ablation.py known --window window_known

# After every blinded pack has been generated
python -B -u run_ablation.py --mode both
python -B -u window_sensitivity.py --mode both
python -B audit_ablation.py both --window window_both
```

The combined analysis repeats the known arm and shares each bootstrap sample between both conditions. It can run without a previous known-only analysis. Fixed weights, score hashes and cache checks are written to `locks.json` before replay opens held-out panels and targets. No individual score, prediction, rank, outcome or bootstrap sample is exported. A complete run writes `verify.json` after checking the historical estimates and intervals, the fixed weights and the quota identities.

## Selector design

The full model is the earlier four-expert joint selector. Small combines weighted midranks of an aligned regression, a half-value offset, a value prior with a ridge correction and a cross-feature regression. Broad averages the wide regression, the cross regression, a timing ratio and negative time to the target. The two remaining experts are MTGP and residual-corrected MTGP. For positive training gains with effective support r, the gate uses m = exp(−0.5 ((b−r)/0.115)²) and p = sigmoid((b−r)/0.12). Its weights are ((1−m)(1−p), (1−m)p, m(1−m), m²).

For the blind arm only the panel collection and release coordinates enter feature extraction. Remove the target horizon, both differences from the target, normalized timing ratios, horizon-dependent innovation, novelty, shrinkage, bridge, age interaction and associated log or product terms. Broad then averages the wide and cross regressions equally. The reader and GP use newly fitted blind caches with a zero target coordinate. Zero lies before panel collection in the GP coordinate system and serves only as a fixed ablation convention.

| Policy | Change from full |
| --- | --- |
| no_sim | Omit V, MI, disagreement, confidence and all transformations and interactions based on them. Remove both V offsets. Fit the prior regression to observed gain on remaining covariates with penalty 10. The half-value regression would duplicate alignment and is omitted. Retain analytic neural summaries such as the conditional variance fraction, spread and inter-seed dispersion. |
| no_gp | Remove GP and log-GP covariates, raw and corrected GP experts and their baselines. The two remaining gate weights are 1−p and p. |
| neither | Apply both removals together. All four variants share the same outcome reader within a time condition. |
| history_only | Fit one ridge on age and presence of prior bicarbonate, glucose, anion gap, bicarbonate, single-draw status and log historical draw count. |
| timing_only | Fit one ridge on panel collection, release and delay. In the known arm include both intervals to the target and both horizon ratios. |
| best_fixed | Search all 1,771 four-expert simplex weights in steps of 0.05 by inner utility. Prefer the closest to equal weights within 1e−12 of the maximum. Use that one vector for all budgets in this outer fold. |

The history and timing regressions use penalty 2 and inner out-of-fold signed gains. Other controls give single-expert ranks, direct simulated V and MI, prior IQR and, only in the known arm, negative seconds to target from panel release. Fixed-weight tuning holds out each of the four inner blocks in turn, fits the residual regressions on the other three and averages utility across the four budgets. Underlying readers for those other blocks may have seen the inner validation patients. No third reader training level was added. Outer patients remain excluded from all learning in their own fold.

## Reading the results

- In `gains.csv`, gain is random CRPS at the same nominal budget minus the policy CRPS. Higher gain and lower CRPS are favorable. The four budget percentages are 10, 25, 50 and 75. The mean is the equal-weight average of the four estimates within each replicate. `reader.csv` gives hidden and all-read CRPS, the signed reduction and the simulation mean. Underestimation is observed reduction minus anticipated reduction.
- In `contrasts.csv`, each difference is left minus right. Within a condition the left side is full. Cross-condition rows compare blind minus known for the named policy. The random reference changes when the reader changes. Compare absolute policy CRPS as well as gain. Fold wins and losses use gain differences and a tolerance of 1e−10.
- The primary decision quota uses equal patient mass within fold. Weighted midranks and fractional tied-cutoff allocations are recomputed for each sample. Intervals are 2.5th and 97.5th percentiles of 4,000 paired patient bootstrap replicates stratified by outer fold. Regressions, readers, GP experts and gates stay fixed. These intervals exclude model-fitting uncertainty and exploratory selection or multiplicity adjustments.
- The window analysis recovers scores from the same inner packs, reuses the locked coefficients and verifies score hashes before evaluation. For equal-window quotas, each window contributes its sampled patient's multiplicity, then weights are normalized within fold. This removes the dependence of decision weights on each patient's final count of windows. It still assumes an available batch and retains the historical training weights.
- In the window `summary.csv`, quota identifies the allocation rule. Patient and window columns refer to the evaluation weights. Mass is the realized fraction read. Gain uses a random comparator at nominal budget b. Gain at mass uses a random comparator at the realized fraction under that evaluation weighting in each fold. The two gains coincide when decision and evaluation weights match. Patient summaries pool folds by patient counts. Window summaries pool by sampled window counts, which can vary between bootstrap draws.
- In the window `contrasts.csv`, quota compares equal-window minus equal-patient allocation. Policy compares full minus a control at equal-window allocation. Mode compares blind minus known under equal-window allocation.
