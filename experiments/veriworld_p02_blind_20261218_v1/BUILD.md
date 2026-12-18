# Blind BHB value calibration and budget gating

The [report](实验报告.md) links three successive analyses. From this directory run `python -B audit.py` to check all aggregate tables using the standard library. The analysis order and shared controls are described in [protocol.md](protocol.md), [refinement.md](refinement.md) and [membership.md](membership.md).

## Restricted reproduction

Use a fresh private directory named veriworld_p02_blind_20261218_v1 next to the previous authorized working directories. Retain the original [blind BHB files](../veriworld_p0_20261218_v2/BUILD.md), including their original private training packs and libraries, and the earlier veriworld_wm_20261217_v1 and veriworld_nested_bhb_20261218_v1 inputs. Only trusted original cache files should be loaded. Public aggregate files alone cannot regenerate the experiments. Use one allocated L20 or equivalent CUDA device with PyTorch 2.5.1 and CUDA 12.4. The commands below are the serial equivalent of the GPU jobs. The first two jobs can use distinct devices.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${GPU}"
mkdir -p results
python -u forward_gp.py
python -u scenario.py
python -u lock.py
python -u replay.py
python -u refine.py
python -u membership.py
python -u stability.py
python -B audit.py
```

In the final source, replay.py accepts optional result and input directory names so that the follow-up analyses can use identical scoring logic. Each policy batch includes the previous batch as controls. The two expanded runs reproduce all previous point scores and interval limits. Repeated execution can change binary torch serialization digests. All scripts and data comparisons use the manifest of the corresponding run.

## Reading the files

- Results are cumulative in results/, followup/ and membership/. The final gains.csv, folds.csv and paired.csv contain the final family and controls. For contrasts between earlier families read the earlier paired.csv files. A positive gain means a lower CRPS than the same-budget random comparator. The primary estimand is patient. Matched uses equal-window quotas and patient-weighted outcomes at the realized weighted fraction. Window uses equal-window quotas and equal-window outcomes. Wins count positive fold means, without inference from treating folds as independent.
- The policy prefix prior identifies the old blind controls. Utility uses soft gate optimization. Signed calibrates positive and negative scores jointly. Moments fits displacement and signed direction. Consensus, split and ensemble refer to training-bootstrap alternatives. Admission is the final soft membership strategy. No_sim, no_gp, neither, fixed and mean identify the ablations. The suffix tilt uses an asymmetric reward. These are retrospective policy diagnostics with a shared reader.
- Calibration columns use signed estimates and observed per-report gain in mmol/L. MSE has squared units. The labels bagged_moments and raw_V in calibration.csv correspond to ensemble_mean and direct_sim in mse_pairs.csv. Deletions are patient-pool perturbations under frozen models. They do not refit on 131 patients.
- This archive contains aggregate outcomes and checksums. It excludes individual records, training caches, private scores, personal identifiers, GPU logs and checkpoints.
