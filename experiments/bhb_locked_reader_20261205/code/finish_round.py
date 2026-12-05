"""Collect private scores and publish verified aggregate files only."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[4];NAME=SRC.name
TMP=ROOT/"tmp"/NAME
OUT=ROOT/"现在的研究工作"/"实验结果"/NAME
REPO=TMP/"public-checkout"
REMOTE="/localdir/shuwei/"+NAME
SSH=["-o","BatchMode=yes","-o","ConnectTimeout=12","-F",str(Path.home()/".ssh"/"dka_codex"/"config-shuwei")]
PUBLIC=("实验报告.md","five_benches.csv","post_read_crps.csv","paired.csv","seeds.csv","verification.json","previous_diagnostics.json","paired_improvement.png")
CODE=("diagnostics.py","residuals.py","experiment.py","parent_hashes.json","launch.py","score_round.py","finish_round.py")
def run(cmd,**kw):
    return subprocess.run(cmd,cwd=ROOT,check=True,**kw)
def state(name,**info):
    p=TMP/"postprocess.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(dict(state=name,**info),ensure_ascii=False),encoding="utf8");tmp.replace(p)
def git(*args):
    return run(["git","-C",str(REPO),*args],capture_output=True).stdout
def publish():
    if not (REPO/".git").exists():
        run(["git","clone","--depth","1","https://github.com/ddddoki/EHR-WM-BHB.git",str(REPO)],capture_output=True)
    exp=Path("experiments")/NAME
    paths=[]
    for group,base,names in (("code",SRC,CODE),("results",OUT,PUBLIC)):
        dest=REPO/exp/group;dest.mkdir(exist_ok=True,parents=True)
        for f in names:shutil.copyfile(base/f,dest/f);paths.append(dest/f)
    manifest={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in PUBLIC}
    for folder in (OUT,REPO/exp/"results"):(folder/"SHA256.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    paths.append(REPO/exp/"results"/"SHA256.json")
    idx=REPO/"README.md";txt=idx.read_text(encoding="utf8");rp=exp.as_posix()
    if rp not in txt:idx.write_text(txt.rstrip()+"\n\n## 固定 M1 和默认读报器的四模块复评\n\n[五项比较]("+rp+"/results/实验报告.md) · [评分表]("+rp+"/results/five_benches.csv) · [配对区间]("+rp+"/results/paired.csv)\n",encoding="utf8")
    git("-c","core.autocrlf=false","add","--","README.md",rp);git("-c","core.whitespace=cr-at-eol","diff","--cached","--check")
    if git("diff","--cached","--name-only"):git("commit","-m","Evaluate four residual heads on a locked BHB reader")
    git("fetch","origin","main");git("rebase","FETCH_HEAD");git("push","origin","HEAD:main");git("fetch","origin","main")
    sha=git("rev-parse","HEAD").decode().strip();git("merge-base","--is-ancestor",sha,"FETCH_HEAD")
    for path in paths:assert git("show","FETCH_HEAD:"+path.relative_to(REPO).as_posix())==path.read_bytes()
    return sha
def main():
    os.chdir(ROOT);TMP.mkdir(exist_ok=True,parents=True)
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUTF8="1")
    state("waiting")
    for _ in range(360):
        try:
            st=json.loads(run(["ssh",*SSH,"dka-new-jump","cat "+REMOTE+"/job-status.json"],capture_output=True,timeout=30).stdout)
        except (subprocess.SubprocessError,ValueError):
            time.sleep(10);continue
        if st["state"]=="failed":raise RuntimeError(st["error"])
        if st["state"]=="finished":break
        time.sleep(10)
    else:raise TimeoutError("remote job status")
    state("collecting")
    arc=TMP/"scores_PRIVATE.tgz"
    for retry in range(4):
        try:run(["scp","-q",*SSH,"dka-new-jump:"+REMOTE+"/scores_PRIVATE.tgz",str(arc)],timeout=180);break
        except subprocess.SubprocessError:
            if retry==3:raise
            time.sleep(5)
    expected={f"{s}-{e}" for s in (1204,4921,7351) for e in ("done.json","dev_PRIVATE.npz","outer_PRIVATE.npz")}
    with tarfile.open(arc) as t:
        assert {m.name for m in t.getmembers()}==expected and all(m.isfile() for m in t.getmembers())
        t.extractall(TMP,filter="data")
    state("scoring");run([sys.executable,"-X","utf8",str(SRC/"score_round.py")])
    state("publishing")
    for retry in range(3):
        try:commit=publish();break
        except subprocess.SubprocessError:
            if retry==2:raise
            time.sleep(7)
    state("published",commit=commit)
if __name__=="__main__":
    try:main()
    except BaseException as err:
        state("failed",detail=repr(err));raise
