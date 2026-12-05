"""Publish the named aggregate results and source; verify against remote Git blobs."""
from pathlib import Path
import hashlib,json,shutil,subprocess
SRC=Path(__file__).resolve().parent;ROOT=SRC.parents[4];NAME=SRC.name
OUT=ROOT/"现在的研究工作"/"实验结果"/NAME;REPO=ROOT/"tmp"/NAME/"public-checkout"
PUBLIC=("实验报告.md","cohort_diagnostics.json","five_benches.csv","read_crps.csv","paired.csv","joint_axes.csv","prior_target.csv","strata.csv","verification.json","paired_improvement.png","prior_secondary.csv","prior_secondary_verification.json","retained_five_benches.csv","retained_read_crps.csv","retained_paired.csv","retained_joint_axes.csv","retained_verification.json","retained_improvement.png")
CODE=("chemistry.py","stages.py","experiment.py","diagnose.py","circuit_axes.py","hashes.json","launch.py","score_revision.py","prior_challenger.py","launch_prior.py","complete.py","stratified.py","follow.py","follow_score.py","secondary_score.py","finish_report.py","publish.py")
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
    if ref not in s:index.write_text(s.rstrip()+"\n\n## 稀疏病历的化验轨迹迁移与五项复评\n\n[实验与误差分解]("+ref+"/results/实验报告.md) · [固定 M1 的五项比较]("+ref+"/results/retained_five_benches.csv) · [配对区间]("+ref+"/results/retained_paired.csv)\n",encoding="utf8")
    git("-c","core.autocrlf=false","add","--","README.md",ref)
    git("-c","core.whitespace=cr-at-eol","diff","--cached","--check")
    if git("diff","--cached","--name-only"):git("commit","-m","Evaluate cohort-sensitive sparse BHB prediction and joint chemistry transport")
    git("fetch","origin","main");git("rebase","FETCH_HEAD");git("push","origin","HEAD:main");git("fetch","origin","main")
    sha=git("rev-parse","HEAD").decode().strip();git("merge-base","--is-ancestor",sha,"FETCH_HEAD")
    for f in public:assert git("show","FETCH_HEAD:"+f.relative_to(REPO).as_posix())==f.read_bytes()
    print("verified",sha)
if __name__=="__main__":main()
