# Reproducing the BHB ranking and risk study

From this archived experiment folder, run `python code/audit.py` with standard Python to verify the aggregate identities. Run `python code/figure.py` with NumPy and Matplotlib to regenerate the vector and raster panels. The report uses the term “previous” for joint in both batches. The older control labeled VeriWorld is the earlier budget policy and is retained for historical comparability.

## Restricted computation

Use an authorized private run of the earlier [nested BHB study](../../veriworld_nested_bhb_20261218_v1/code/BUILD.md) and [ranking study](../../veriworld_nested_upgrade_20261218_v1/code/BUILD.md). These two runs must be complete and adjacent to the new private directory, along with their original dependencies. Copy this folder's Python files into the new private directory. Use the prior working layout in which the Python modules sit directly inside each run directory. Provide work_PRIVATE as a link to the previous ranking run's directory of that name, and density_PRIVATE.npy as a link to the earlier nested run's private density cache. Do not publish either input. Retain the previous results4 directory for matching. Choose one suitable GPU after checking available resources. Set CUDA_VISIBLE_DEVICES to its index. This run used PyTorch 2.5.1, CUDA 12.4 and L20 GPUs.

Run the following from the new private directory. Keep the generated private directory there. Only aggregated CSVs and the lock and check manifests belong in the public results folder.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python stabilize.py
python score.py
python risk.py
python account.py
python audit.py
python figure.py
```

## What each step does

- stabilize.py reconstructs the joint ranker and verifies every original score against the previous run. It builds five rank variants. The smooth reference uses inner validation predictions from regressions fit on the other inner blocks, with a Gaussian CDF and bandwidth 1.06 times the weighted standard deviation times the training patient count to the power −0.2. The bagged regression averages 256 patient resamples with the reference held fixed. The outer patients are excluded from all fitting and reference construction. This is an exploratory use of inner cross-fitted features, with no third level of reader fitting.
- score.py replays the same forecasts and patient weights. The window mode permits separate decisions at different origins. The report sensitivity groups windows sharing one target draw and the same panel collection and release times to the nearest second, checking patient, outcome and values for agreement. It takes weighted means of the scores in a group and shares the action. Report mode preserves the original weighted quota and need not read exactly half the unique reports by count. Grouping is retrospective and is not a claim about online availability of future origins.
- risk.py draws 512 scrambled Sobol scenarios for each of the three ensemble members. Each synthetic panel and BHB value share latent randomness. The member's marginal outcome quantile maps the draw to the pooled scale. The signed CRPS change is integrated on the shared 96-node grid. The original expected squared CDF shift is independently checked. The synthetic positive part, negative magnitude, negative fraction and standard deviation are available as features. Only inner training outcomes supply regression targets. The script verifies the old locks and writes new locks before the replay of the current variants.
- account.py computes changes in positive gains and avoided losses at each original budget and checks their sum against the paired result, including the paired interval. In report mode the decision is shared and signs are taken at the original window level.
- For each model the reader and fitted parameters stay fixed in uncertainty analyses. Each of 4,000 patient draws is stratified by held-out fold. Joint and its variants recompute batch-dependent midranks and quotas for each resample or deletion. The old locked_joint diagnostic and the historical comparison scores remain fixed with quotas reassigned. Leading controls are chosen on full point estimates for paired intervals and reselected on each draw for simultaneous wins. Ties share fractional allocations. Bootstrap intervals are descriptive and omit training, model search and multiplicity uncertainty.
- In summary.csv, main means 10, 25, 50 and 75 percent. Additional contains the ten intermediate budgets, all contains all fourteen. Both batches report gains over random reading and differences against joint. Renaming risk files is unnecessary. The study reuses prior patients and the retrospective target horizon. Further validation requires new data.
