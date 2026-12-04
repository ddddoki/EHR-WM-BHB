"""Copy only the matched OOF distribution parameters into the private research cache."""
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile

RUN = "bhb_report_innovation_20261204"
DEST = Path("tmp") / RUN
REMOTE = """
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/localdir/shuwei')
files={}
for fold in range(3):
    ref='ncd-fold%d_PRIVATE.npz'%fold
    files[ref]=(root/'bhb_brier_pool_20261204'/ref,['moments','read_moments','rows'])
    for seed in (1204,4921,7351):
        name='%d-main-%d-oof_PRIVATE.npz'%(seed,fold)
        files[name]=(root/'bhb_sparse_routing5_20261204'/name,[a+'_'+k for a in ('blind','read') for k in 'wms'])
payload=BytesIO()
with ZipFile(payload,'w') as output:
    for name,(path,fields) in files.items():
        block=BytesIO()
        with ZipFile(path) as source,ZipFile(block,'w',ZIP_DEFLATED) as dest:
            for field in fields:
                member=field+'.npy'
                dest.writestr(member,source.read(member))
        output.writestr(name,block.getvalue())
sys.stdout.buffer.write(payload.getvalue())
"""


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    config = Path.home() / ".ssh/dka_codex/config-shuwei"
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-F", str(config),
                             "dka-new-jump", "python3 -"], input=REMOTE.encode(),
                            stdout=subprocess.PIPE, check=True)
    with ZipFile(BytesIO(result.stdout)) as bundle:
        assert len(bundle.namelist()) == 12 and bundle.testzip() is None
        for name in bundle.namelist():
            assert Path(name).name == name and name.endswith("_PRIVATE.npz")
            (DEST / name).write_bytes(bundle.read(name))
    print("Staged twelve archived distribution files.")
