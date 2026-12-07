"""Stage the legacy reader code and training-only arrays, never evaluation examples."""
from pathlib import Path
import io
import shutil
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
TMP=HERE.parents[4]/"tmp"
STAGE=TMP/HERE.name/"reader"


def main():
    local={
        "bhb_large_pretrain_20261204":["cohort.json",*[f"train-{k}.npz" for k in "PAB"]],
        "bhb_sparse_routing5_20261204":[f"train-{k}-meta_PRIVATE.npz" for k in "PAB"],
        "bhb_full_m1_m5_20261205":["folds_PRIVATE.npz"],
        "bhb_unified_heads_20261205":["train-BtoA_PRIVATE.npy"],
    }
    for dirname in ("bhb_large_pretrain_20261204","bhb_sparse_routing5_20261204","bhb_sparse_readout_20261204",
                    "bhb_sparse_readout_rerun_20261204","bhb_full_m1_m5_20261205","bhb_brier_pool_20261204",
                    "bhb_report_risk_20261204","bhb_orthogonal_read_20261205","bhb_six_revision_20261205",
                    "bhb_robust_panel_20261205","bhb_conditional_pool_20261205","bhb_latent_response_20261205",
                    "bhb_against_anchor_20261205","bhb_unified_heads_20261205","bhb_locked_reader_20261205",
                    "bhb_cohort_revision_20261205","bhb_fixed_three_prior_20261205"):
        dest=STAGE/dirname;dest.mkdir(exist_ok=True,parents=True)
        for f in (HERE.parent/dirname).glob("*.py"):shutil.copyfile(f,dest/f.name)
    remote=[]
    for dirname,files in local.items():
        for name in files:
            path=Path(dirname)/name
            if (TMP/path).exists():shutil.copyfile(TMP/path,STAGE/path)
            else:remote.append(path.as_posix())
    for s in (1204,4921,7351):
        remote.extend(f"bhb_sparse_readout_rerun_20261204/{s}-{k}-oof_PRIVATE.npz" for k in "AB")
        remote.extend(f"bhb_sparse_routing5_20261204/{s}-main-{k}-oof_PRIVATE.npz" for k in range(3))
    remote.extend(f"bhb_brier_pool_20261204/ncd-fold{k}_PRIVATE.npz" for k in range(3))
    cmd="cd /localdir/shuwei && test \"$(findmnt -no SOURCE -T .)\" = '192.168.9.19:/volume1/Share' && tar czf - "+" ".join(remote)
    archive=subprocess.check_output(["ssh","-o","BatchMode=yes","-F",str(Path.home()/".ssh/dka_codex/config-shuwei"),"dka-new",cmd])
    with tarfile.open(fileobj=io.BytesIO(archive),mode="r:gz") as t:
        assert set(t.getnames())==set(remote)
        for item in t:
            assert item.isfile() and item.name in remote
            (STAGE/item.name).write_bytes(t.extractfile(item).read())
    # Apply the archived readout fit over the native three patient folds.
    source=STAGE/"bhb_unified_heads_20261205/fold_prior.py"
    code=source.read_text(encoding="utf8")
    assert code.count("for f in range(10):")==1
    source.write_text(code.replace("for f in range(10):","for f in torch.unique(fold).tolist():"),encoding="utf8")
    print("Staged training-only inputs and legacy reader sources.")


if __name__=="__main__": main()
