# Budget mechanism checks

Run `python code/audit.py` from the archived experiment directory for checks on the public aggregates. Run `python code/figure.py` with NumPy and Matplotlib for the two-panel figure. These checks do not require clinical records.

## Restricted replay

Use a fresh private working folder next to the original working directories for [the stability study](../../veriworld_selection_stability_20261218_v1/code/BUILD.md), [the joint candidate](../../veriworld_nested_upgrade_20261218_v1/code/BUILD.md), [the nested reader](../../veriworld_nested_bhb_20261218_v1/code/BUILD.md) and their dependencies. Copy the Python scripts in code to the new folder, preserving markers/. The earlier stability study needs its original locks.json, budgets.csv, scripts and new_PRIVATE cache. Link work_PRIVATE to the earlier joint candidate's directory of that name and density_PRIVATE.npy to the nested reader's private density cache. Use an authorized single CUDA device after checking its load. Use a separate device for the marker script if running concurrently. Tested with L20, PyTorch 2.5.1 and CUDA 12.4.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python transfer.py
python gatefit.py && touch training.done
python mechanism_replay.py
python supplement.py
python simulation.py
(cd markers && python marker_gate.py)
python audit.py
python figure.py
```

The marker replay requires earlier private working folders listed in [its notes](../results/markers/markers.md). No clinical files or individual rankings belong in the public archive.

## BHB design

The comparison uses the existing patient split and cached reader. Each of five held-out folds receives a policy trained only on the other four. Within those four training blocks, fit the residuals on three and score the fourth. Repeat for all four validation blocks. These are cross-fitted residual models on existing inner out-of-fold features. The underlying readers producing the three other blocks may have seen the inner validation patients. There was no third level of reader refitting. The held-out outer patients remain excluded from the fold's fitting. Refit the branch models on the four blocks and check them against frozen earlier predictions. Retrospective horizons include the later target draw time.

In the four-branch family, small and broad combine weighted midranks of pre-disclosure regressions and timing covariates. The other two components use MTGP and residual-corrected MTGP. Let r be the effective fraction of positive gains in the training sample. With m = exp(−0.5 ((b−r)/0.115)²) and p = sigmoid((b−r)/0.12), joint uses weights ((1−m)(1−p), (1−m)p, m(1−m), m²). The two-branch family instead uses the original raw residual scores and the empirical fraction of bootstrap support estimates above b. The two families share the reader and outer folds.

- Main is the equal mean of gains at 10%, 25%, 50% and 75%. All covers 14 budgets from 10% through 75% at five-point intervals. Extra covers the ten intermediate settings. These correlated settings are evaluated on the same patients.
- best_fixed uses the maximum mean realized inner utility over a simplex in 0.05 steps for four experts or 0.01 steps for two. Ties favor equal weights. The same coefficients apply at every budget in an outer fold. The mean_gate uses the four primary settings' mean coefficients. The four-branch linear gate interpolates between the 10% and 75% coefficients. fixed_transition sets r to 0.25. The two-branch linear alternative uses 1−b as the history coefficient.
- utility and utility_fixed use the same soft quota objective and Adam for 64 steps. Four learned knot vectors or one constant vector are normalized by softmax. The objective divides mean inner gain by mean absolute gain, then subtracts 0.01 times squared distance from uniform and 0.02 times mean squared weight changes divided by the corresponding budget spacings. The fitted knots are linearly interpolated. Evaluation uses hard quotas with fractional boundary ties.
- supplement.py adds the single experts plus uniform as a reduced menu, and a dynamic programming sensitivity using the exact inner quota objective. The path penalty is 0.005 times the sum of squared vector changes divided by the corresponding budget spacings. The two-expert version uses 41 grid values and therefore matches the marker sensitivity parameterization. These checks were added after seeing the main comparison.
- transfer.csv fixes the score at source and applies the target quota. The diagonal is verified against the prior study. In cutoff.csv, local_net uses windows whose weighted fixed-policy rank interval intersects the ±5 percentage point neighborhood of the fixed cutoff. All differences in that file use best_fixed as reference. Local plus nonlocal and positive change plus loss avoided each reproduce the total difference. Traded is half the weighted absolute action difference. In stability.csv, dropped is the mass previously read and then removed as the budget grows. Rank_shift is the weighted absolute change of score midranks.
- Report sensitivity shares a decision across windows grouped by target draw and identical panel collection and release times, verified against recorded values. The original patient weights and weighted quota are preserved. Signs in the gain decomposition remain at the window level.
- Percentile intervals use 4,000 paired patient bootstrap samples stratified by outer fold. Recompute expert midranks and allocations per bootstrap sample. The reader, fitted regressions and learned gates remain fixed. Intervals do not cover training, researcher choice or multiplicity. All clinical results are retrospective.
- simulation.py is independent of the clinical files. For each repetition use 132 training samples for the effective positive fraction and 500 evaluation samples. Set U uniform on [0,1], t = U^1.5/2 and a fair sign R. The outcome is Bernoulli with probability 0.5 + R t. The hidden prediction is 0.5. CRPS for this binary support is squared probability error, and the expected gain equals t². Synthetic branch scores have either no noise, independent noise of equal variance, or different noise schedules. In the final condition interchange the first two heterogeneous experts while preserving the observations. Regret is measured against a fractional top-budget oracle using the true expected gain. The MC standard error summarizes 512 independent repetitions.
