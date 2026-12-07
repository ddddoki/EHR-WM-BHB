"""Publish the named aggregate results and source; verify against remote Git blobs."""
from pathlib import Path
import hashlib,json,shutil,subprocess
SRC=Path(__file__).resolve().parent;ROOT=SRC.parents[4];NAME=SRC.name
OUT=ROOT/"现在的研究工作"/"实验结果"/NAME;REPO=ROOT/"tmp"/NAME/"public-checkout"
PUBLIC=("实验报告.md","cohort_flow.csv","five_benches.csv","read_crps.csv","paired.csv","checks.json","energy_checks.csv","paired_improvement.png")
CODE=("protocol.json","export_member.py","ensemble.py","run_fixed.py","parent_reference.py","circuit_reference.py","score_fixed.py","report.py","publish.py")
def git(*args):return subprocess.check_output(["git","-C",str(REPO),*args])
def main():
    if not (REPO/".git").exists():subprocess.run(["git","clone","--depth","1","https://github.com/ddddoki/EHR-WM-BHB.git",str(REPO)],check=True)
    exp=Path("experiments")/NAME;public=[]
    hashes={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in PUBLIC}
    (OUT/"SHA256.json").write_text(json.dumps(hashes,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    for folder,base,files in (("code",SRC,CODE),("results",OUT,PUBLIC+("SHA256.json",))):
        dest=REPO/exp/folder;dest.mkdir(exist_ok=True,parents=True)
        for f in files:shutil.copyfile(base/f,dest/f);public.append(dest/f)
    index=REPO/"README.md";s=index.read_text(encoding="utf8");ref=exp.as_posix()
    if ref not in s:index.write_text(s.rstrip()+"\n\n## 三个 M1 等权融合的固定组合\n\n[固定组合与评测]("+ref+"/results/实验报告.md) · [两组五项比较]("+ref+"/results/five_benches.csv) · [配对区间]("+ref+"/results/paired.csv)\n",encoding="utf8")
    git("-c","core.autocrlf=false","add","--","README.md",ref)
    git("-c","core.whitespace=cr-at-eol","diff","--cached","--check")
    if git("diff","--cached","--name-only"):git("commit","-m","Lock and evaluate the three-prior BHB probability ensemble")
    git("fetch","origin","main");git("rebase","FETCH_HEAD");git("push","origin","HEAD:main");git("fetch","origin","main")
    sha=git("rev-parse","HEAD").decode().strip();git("merge-base","--is-ancestor",sha,"FETCH_HEAD")
    for f in public:assert git("show","FETCH_HEAD:"+f.relative_to(REPO).as_posix())==f.read_bytes()
    print("verified",sha)
if __name__=="__main__":main()
