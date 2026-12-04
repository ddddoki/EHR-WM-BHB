"""Stage the exact NCD-only classes and signed original fold order in the private work area."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import sysconfig

HERE=Path(__file__).resolve().parent
OUT=Path('tmp')/HERE.name
D=HERE.parent
def code(path,name,method=None):
    src=path.read_text(encoding='utf-8-sig')
    cls=next(x for x in ast.parse(src).body if isinstance(x,ast.ClassDef) and x.name==name)
    if method:
        cls.body=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==method]
    return ast.unparse(cls)
def main():
    package=OUT/'ncd_runtime'
    package.mkdir(exist_ok=True,parents=True)
    header='import torch\nfrom torch import nn\nfrom ncdssm.models import NCDSSMNL\nfrom ncdssm.models.components import GaussianOutput, AuxInferenceModel\n'
    wrapper=header+code(D/'bhb_sparse_six_20261130_v1/models.py','External','__init__')+'\n'+code(D/'bhb_five_20261204/models5.py','NCD')+'\n'
    (package/'ncd_only.py').write_text(wrapper,encoding='utf8')
    library=D.parents[1]/'模型代码/third_party/NCDSSM/src/ncdssm'
    keys=Path('tmp/bhb_large_pretrain_20261204/train-B-keys_PRIVATE.gz')
    with tarfile.open(OUT/'ncd_runtime_PRIVATE.tgz','w:gz') as z:
        z.add(package/'ncd_only.py',arcname='ncd_runtime/ncd_only.py')
        for p in sorted(library.rglob('*.py')):
            z.add(p,arcname='ncd_runtime/ncdssm/'+p.relative_to(library).as_posix())
        ode=Path(sysconfig.get_path('purelib'))/'torchdiffeq'
        assert (ode/'__init__.py').is_file()
        for p in sorted(ode.rglob('*.py')):
            z.add(p,arcname='ncd_runtime/torchdiffeq/'+p.relative_to(ode).as_posix())
        z.add(keys,arcname=keys.name)
        z.add(Path('tmp/bhb_five/NCDSSM-NL-B.pt'),arcname='ncd_runtime/frozen-NCD.pt')
    assert library.is_dir()
if __name__=='__main__':main()
