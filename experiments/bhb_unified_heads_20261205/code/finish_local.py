"""Fetch completed protected outputs, score, and publish only named aggregate artifacts."""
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
ROOT=SRC.parents[4]
NAME=SRC.name
TMP=ROOT/"tmp"/NAME
OUT=ROOT/"现在的研究工作"/"实验结果"/NAME
REPO=TMP/"public-checkout"
SSH=["-o","BatchMode=yes","-o","ConnectTimeout=12","-F",str(Path.home()/".ssh"/"dka_codex"/"config-shuwei")]
REMOTE="/localdir/shuwei/"+NAME
PUBLIC=("scores.csv","paired.csv","seeds.csv","budgets.csv","strata.csv","primary.csv","B1_strata.csv","verification.json","实验报告.md","两项主要差距.png")
SCRIPTS=("prepare_alignment.py","data.py","fold_prior.py","laws.py","nets.py","unified_fit.py","run.py","launch.py","score_sources.py","score_policy.py","evaluate.py","summarize.py","finish_local.py","anchor.json")
def run(cmd,**kw):
    return subprocess.run(cmd,check=True,cwd=ROOT,**kw)
def status(state,**kw):
    dst=TMP/"postprocess.json";tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(dict(state=state,time=time.time(),**kw),ensure_ascii=False),encoding="utf8");tmp.replace(dst)
def git(*args):
    return run(["git","-C",str(REPO),*args],capture_output=True).stdout
def publish():
    exp=Path("experiments")/NAME;r=REPO/exp/"results";s=REPO/exp/"code"
    r.mkdir(exist_ok=True,parents=True);s.mkdir(exist_ok=True,parents=True)
    for f in PUBLIC:shutil.copyfile(OUT/f,r/f)
    for f in SCRIPTS:shutil.copyfile(SRC/f,s/f)
    hashes={f:hashlib.sha256((r/f).read_bytes()).hexdigest() for f in PUBLIC}
    manifest=json.dumps(hashes,indent=2,ensure_ascii=False)+"\n"
    for p in (r,OUT):(p/"SHA256.json").write_text(manifest,encoding="utf8")
    index=REPO/"README.md";txt=index.read_text(encoding="utf8");path=exp.as_posix()
    if path not in txt:
        index.write_text(txt.rstrip()+"\n\n## 统一 M1 与四个百万参数增量模块 · 2026-12-05\n\n[分模块实验报告]("+path+"/results/实验报告.md) · [全量评分]("+path+"/results/scores.csv) · [患者配对区间]("+path+"/results/paired.csv)\n",encoding="utf8")
    git("-c","core.autocrlf=false","add","--","README.md",path)
    git("-c","core.whitespace=cr-at-eol","diff","--cached","--check")
    if git("diff","--cached","--name-only"):git("commit","-m","Evaluate unified sparse EHR prior and four task-specific adapters")
    git("fetch","origin","main");git("rebase","FETCH_HEAD");git("push","origin","HEAD:main");git("fetch","origin","main")
    sha=git("rev-parse","HEAD").decode().strip()
    git("merge-base","--is-ancestor",sha,"FETCH_HEAD")
    for fname,target in [(f,r/f) for f in (*PUBLIC,"SHA256.json")]+[(f,s/f) for f in SCRIPTS]:
        key=target.relative_to(REPO).as_posix()
        assert git("show","FETCH_HEAD:"+key)==target.read_bytes(),fname
    return sha
def main():
    os.chdir(ROOT);os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    status("waiting_for_training")
    for _ in range(1440):
        try:
            result=run(["ssh",*SSH,"dka-new-jump",f"cat {REMOTE}/job-status.json"],capture_output=True,timeout=35)
            st=json.loads(result.stdout)
        except (subprocess.SubprocessError,ValueError):
            time.sleep(30);continue
        if st["state"]=="failed":raise RuntimeError(st.get("message","training failed"))
        if st["state"]=="finished":break
        time.sleep(25)
    else:raise TimeoutError("remote result bundle unavailable")
    status("transferring")
    archive=TMP/"scores_PRIVATE.tgz"
    for tries in range(4):
        try:run(["scp","-q",*SSH,"dka-new-jump:"+REMOTE+"/scores_PRIVATE.tgz",str(archive)],timeout=180);break
        except subprocess.SubprocessError:
            if tries==3:raise
            time.sleep(10)
    with tarfile.open(archive) as t:
        members=t.getmembers()
        assert len(members)==81 and all(m.isfile() and Path(m.name).name==m.name and (m.name.endswith("_PRIVATE.npz") or m.name.endswith("-done.json")) for m in members)
        t.extractall(TMP,filter="data")
    status("scoring");run([sys.executable,"-X","utf8","-u",str(SRC/"evaluate.py")])
    status("publishing")
    for tries in range(3):
        try:sha=publish();break
        except subprocess.SubprocessError:
            if tries==2:raise
            time.sleep(20)
    status("published",sha=sha,report=str(OUT/"实验报告.md"))
if __name__=="__main__":
    try:main()
    except BaseException as e:
        status("failed",detail=repr(e));raise
