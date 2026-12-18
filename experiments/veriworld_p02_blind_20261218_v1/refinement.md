# Exploratory follow-up, BHB only

The first run favored the two-moment calibration over a learned linear gate, but the raw GP covariate did not improve its mean score. The following follow-up reuses the same folds after seeing that result. Lock all new arms before evaluating them. Keep the original results separate. None of these comparisons is independent confirmation.

Two approaches test how an extra GP estimate should interact with simulated displacement.

1. Consensus. Use the fraction of simulated uncertainty attributable to disagreement to combine V and a scale-matched forward-GP value. A ridge correction of the resulting predicted displacement targets observed displacement A within the training folds. A second projection targets the signed gain. Without simulated evidence, estimate signed gain from analytic history and reader features with a GP offset when available. Neither A nor any simulation summary enters that ablation.
2. Split. Learn separate multiplicative corrections to expected positive and negative CRPS gain from simulated reports. Adjust for relative GP support using the discrepancy of the normalized GP and simulator in both regressions. With no simulation, directly regress positive and negative outcomes on the remaining covariates. A weak symmetric shrinkage prior stabilizes ratios.

Both use a patient bootstrap ensemble of 128 fits in the training fold. The gate uses an upper signed-gain quantile at tight budgets and a lower quantile for broad budgets. Specifically use 1 minus the reading fraction as the quantile. Fixed control uses the corresponding quantile for the average reading fraction, 0.6. Also report the posterior mean as a second fixed control. These are preferences for model uncertainty, not a theorem that quantiles maximize expected reward. Comparators include the original moment scores averaged over the same training bootstrap, and the new estimators with the first run's asymmetric gate. No gate parameters or quantiles were chosen by a performance sweep.

For each family test complete, without simulated evidence, without GP, without both, fixed gate, and mean score. Keep the same reader, panel history, outer folds and paired bootstrap as in the first run. Do not pool observations across folds before allocating their budget. Reproduce the first experiment's sealed policy values in the follow-up.
