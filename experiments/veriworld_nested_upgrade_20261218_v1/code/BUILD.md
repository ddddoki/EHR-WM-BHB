# BHB selection study

The proposed exploratory candidate is the `joint` row in results3 and the `adaptive` row in results4. candidate.py implements that single score for new budgets. Its weights form a convex combination of an ensemble of predicted gains, MTGP ranks, and ranks of an MTGP value adjusted by a regression on out-of-fold residuals. It requires a pre-read batch and patient-weighted quotas, including the original retrospective forecast horizon. The patient cohort was previously used in model development. No results in this folder constitute a new independent evaluation.

From the archived experiment root, run `python code/audit.py` for the aggregate checks and `python code/figure.py` for the figure. The plots require NumPy and Matplotlib.

## Restricted replay

The GPU scripts require PyTorch, NumPy and authorized access to the original private study inputs. Place the scripts from this directory directly in a fresh private folder alongside the prior veriworld_nested_bhb_20261218_v1 run, with its original imports and working files. Keep the older veriworld_wm_20261217_v1 input and the original nested run's prerequisites as described in its BUILD.md. Private checkpoints, records and scores are deliberately excluded. The reported run used PyTorch 2.5.1, CUDA 12.4 and NVIDIA L20 GPUs.

From the private folder, on a suitable GPU, run the following in order. Recomputing the full reader is unnecessary if the original authorized inner and outer caches are unchanged.

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ln -s ../veriworld_nested_bhb_20261218_v1/density_PRIVATE.npy density_PRIVATE.npy
python extra.py
python evaluate_upgrade.py
python second.py
python third.py
python stress.py
cp results3/deletions.csv deletions.csv
python redo.py
```

- extra.py reconstructs the MTGP rankings for each paired exclusion and estimates pre-read disagreement using the earlier quantile bridge. The realized revision norm is added only for inner training windows. The GP training convention matches the historical control, including panel release time in revealed training examples and draw time in the analytical query.
- policy.py and evaluate_upgrade.py evaluate several predictors and a soft mixture. cutoff.py and second.py include differentiable threshold allocation and a continuous gate using effective positive-gain support. refine.py and third.py evaluate alternate corrections. Each results directory includes every evaluated row, including repeated diagnostics. In stages 1–3, the adaptive label identifies that stage's own main estimator. Its paired differences do not refer to the final candidate.
- candidate.py independently assembles the chosen formula. redo.py verifies scores and ordering against stage 3 before re-evaluating it. Its paired comparisons in results4 use the joint candidate. The previous VeriWorld baseline remains separate. The earlier exploratory rounds informed this final choice, so estimates and nominal paired intervals may be optimistic. Numerical verification is separate from external validation.
- Hurdles use the strongest previous control at each budget. Deletion sensitivity keeps the reader and fitted scores fixed, removes one patient at a time and reallocates within each fold. The per-budget benchmark is recomputed across all 12 previous controls on each deletion. The four-budget mean is an unweighted descriptive summary.
- The fixed panel, thresholds and weighted midranks use pre-disclosure inputs. The horizon still represents the actual time of the next target sample. The control labeled time_seconds handles identical gaps at one-second resolution. The helper labeled time subtracts the two hour-valued times, so floating point near ties may differ. The declared external comparator is time_seconds.

