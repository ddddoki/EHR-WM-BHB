# Patient-nested BHB replay

Use `python code/plot.py` from the archived experiment directory to regenerate the figures with NumPy and Matplotlib. The two CSV directories contain only aggregate scores. `paired_X` means adaptive gain minus X's gain, evaluated jointly. `vs_full` means all-read CRPS minus adaptive CRPS. A positive value favors the adaptive rule in both cases. The nominal 50% budget is half the patient-weighted mass of windows.

## Private reproduction

Full fitting requires licensed records, original task assignments, and an authorized CUDA environment. The public archive excludes individual event histories, target values, rankings, and weights. The input digest assertions check that the exact authorized arrays are in use. A new cohort requires a separate input builder and updated checks.

Copy these scripts into a new private run folder. In adjacent directories keep the prior runs' Python sources from this repository's experiments directory, moving the respective code files up one level for import.

- veriworld_20261216_r2 supplies world.py and evaluate.py.
- veriworld_budget_adaptive_20261217_v1 supplies train.py and selector.py. Its dependencies are veriworld_quarter_20261217_v1/quarter.py and veriworld_mi_fusion_20261217_v1/fusion.py.
- veriworld_wm_20261217_v1 contains the authorized input array, previous fold-specific predictions for checking compact replay, EHR and Health ranking files, and legacy/cv_scores_PRIVATE.npz for MTGP and CircuITS.
- prepare.py and stage_large.py name the private pretraining, routing, panel, endpoint and task keys needed to stage the two training arrays. Load only trusted original files. Neither a frozen reader checkpoint nor a pre-trained selector is used for the new folds.

With one visible GPU per process, the serial equivalent of the parallel run is

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py
python stage_large.py
python nested.py
python assess.py compact
python bigfit.py
python joint.py
python assess.py large
python verify.py
```

Use a fresh directory. Two invocations of bigfit.py on separate GPUs may share it. Exclusive claim files prevent concurrent fitting of the same seed and fold set. The CUDA smoke runs include backward passes before training. The quantile bridge uses the three retrained native marginal distributions in place of the original calibrated marginals. The model and likelihood are implemented in large_model.py. joint.py uses the established quantile alignment, panel likelihood weighting, integration and Sobol procedures. It consumes only pre-disclosure outputs for held-out rankings. The original target collection time remains a retrospective input. All five outer policies are sealed per reader before external-fold scoring in assess.py. Bootstrap intervals are conditional on these fitted policies.

The aggregate verification checks both quota satisfaction and the difference between the two policy CRPS levels by a second calculation. Bootstrap replicates include all members of a sampled patient cluster. Reallocation happens within each fold before averaging with fixed patient counts. Changing the model, gate, budgets or evaluation cohort after inspecting the results requires a new protocol.
