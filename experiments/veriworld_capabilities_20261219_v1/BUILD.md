# BHB reader and selector diagnostics

Use Python 3.10+ to run `python -B audit.py` in the current experiment, with the [previous paired comparison](../veriworld_selector_bench_20261219_v1) beside it. The audit needs only this repository. The [table](results/table.csv) preserves numerical precision before display rounding. The [diagnostics](results/capabilities.csv) use patient weights. The lower and upper columns are pointwise percentile limits from 4,000 paired within-fold resamples of patients, conditional on trained models. Each resample recomputes quotas.

## Scope

- reader measures each fitted forecast system on its own hidden and revealed predictions. The difference is the realized gain. EHR-WM and Health-WM pool the three seed distributions before scoring. CircuITS averages seed-specific scores and simulated values following its original adaptation. Each adapter was fit to this BHB task. The code does not reproduce a published clinical end-to-end benchmark.
- own uses each reader's own realized gain as target. The variance of this target differs across readers. In particular, a reader with almost no forecast change can have very small native value errors. These numbers should not be ranked across different readers.
- shared holds the target fixed to the VeriWorld reader for every method. Raw values from the three external models are evaluated for transfer to this reader. This comparison also keeps the original frozen quota decisions. For the two-stage selector, use the signed mean before budget tilt. For the three direct regressors use the regressions of signed gain. Raw V uses the model's simulated gain. The training mean for random reading and separate nonnegative-slope affine fits for the IQR and MI proxies are scale diagnostics only. Each uses inner out-of-fold labels from the outer training set and none changes the ranking used for policy evaluation.
- MSE is mean squared error relative to realized gain. Bias is the weighted mean estimate minus mean realized gain. Per-reader CRPS, signed differences, bias and mean gain use mmol/L. MSE uses (mmol/L)². In table.csv only the three fields ending in x1000 multiply the gain by 1,000. Empty fields indicate no independent reader. The paired intervals in this archive were not adjusted for multiplicity.

## Restricted replay

This part requires permitted access to MIMIC-IV, original private tensors and the environments described in [the frozen run](../veriworld_frozen_p0_20261218_v1/BUILD.md) and [the selector benchmark](../veriworld_selector_bench_20261219_v1/BUILD.md). Only use trusted private serialized data. Copy the two Python entry points into a fresh sibling directory without prior output. Pin [EHR-WM](https://github.com/Simonlee711/EHR-World-Model/tree/88ab6bdd875bb416d8cab3d56a12d60c96234b2b) and [Health-WM](https://github.com/wujingyipku/Health-World-Model/tree/d52ed37c6800617da82eae537cc5e0d3c3e12b17). Use the upstream experiments/models.py and ehr_world_model/models plus sigreg.py, with ehr_world_model as a namespace package. Expose code/nn.py and code/specs.py as the health package. Include the pinned packages and the previous pandas dependencies on PYTHONPATH. No vendor sources are included here.

Use a single allocated GPU per process and one CPU thread for each of OMP, MKL and OpenBLAS. Use Python 3.11 with PyTorch 2.5.1, CUDA 12.4 and the previous SciPy environment. Set the umask to 077. With CUDA_VISIBLE_DEVICES assigned, run each command once.

```bash
python -Bu native.py EHR
python -Bu native.py Health
python -Bu native.py CircuITS
python -Bu score.py
```

The first three commands may run independently. Each uses five outer folds and seeds 1204, 4921 and 7351. The original training files, fold exclusions, fixed query time, scaling, epoch counts and simulation settings are inherited from the verified wm_fit implementation. The R2 import sets matmul precision to high. Restore highest *after* that import to match wm_fit. An initial diagnostic with the other setting failed on fold zero and was discarded. The accepted replay reproduced all three frozen outer value vectors exactly on all five folds. Only aggregate files can be shared.
