# Reproducing the BHB selector comparison

Run `python plot.py` with Matplotlib to rebuild `results/comparison.png` from the public aggregates. No EHR access is needed for the plot.

## Research environment

The paired replay requires authorized access to the restricted MIMIC-IV environment, the patient partitions, model outputs and caches used in [the frozen protocol](../veriworld_frozen_p0_20261218_v1/BUILD.md). The public repository contains aggregate outputs only. Use a fresh working copy with `run.py` in a sibling directory to the frozen run, without an existing `results/summary.json`. The runner imports that run's metrics and dependencies, checks the frozen state and per-fold digests, and requires NumPy and CUDA-enabled PyTorch. Run `python -B run.py` in that environment. The replay took 19.1 seconds with 39 MiB of peak allocated CUDA tensor memory, excluding earlier training and cache generation.

- Within each outer fold, reuse the 15 pre-read predictors of the no-simulation control. For each regressor select hyperparameters with four inner blocks using patient-weighted squared error on signed gains. Standardization and clipping use the training partition. Refit on the outer training set.
- Ridge and Gaussian kernel ridge use intercepts and penalties 0.001, 0.01, 0.1, 1 and 10 on normalized loss. The Gaussian kernel uses the median positive training squared distance. Nearest neighbors use patient-weighted means with 5, 10, 20 or 40 neighbors.
- Seal the rankings, then replay at patient-weighted quotas with the same frozen BHB reader. Direct adapters use their original saved scores. Use the frozen replay's 4,000 paired patient resamples and recompute allocation in each. Compare the original values within 1e-9 before writing any result files.
- The summary checksums refer to the exact bytes from the compute environment. When verifying them on Windows read the Git blobs or use a checkout without line-ending conversion. Runtime and memory can vary.
