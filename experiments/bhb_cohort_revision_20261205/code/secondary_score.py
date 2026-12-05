"""B1 local recalibration and matched seed-ensemble sensitivity analysis."""
import csv,os,sys,json
from pathlib import Path
import numpy as np
SRC=Path(__file__).resolve().parent;ROOT=SRC.parents[4];os.chdir(ROOT)
sys.path.insert(0,str(SRC.parent/"bhb_unified_heads_20261205"))
from score_sources import pe,b,ep
TMP=ROOT/"tmp"/SRC.name;OUT=ROOT/"现在的研究工作"/"实验结果"/SRC.name
def score(c,w):
    ind=np.arange(c.shape[1])>=c.shape[1]//2
    return ((c-ind.astype(float))**2*w).sum(1)
rows=[]
for sp in ("dev","outer"):
    _,_,mask,_,W=pe.case_data(sp,"A");uu=[];vv=[];rr=[]
    for seed in b.SEEDS:
        with np.load(TMP/f"{seed}-{sp}-localprior_PRIVATE.npz") as f:
            u,v,r=[f[k][mask] for k in ("old","new","full")]
            iw=f["weight"][mask]
        uu.append(u);vv.append(v);rr.append(r)
    base=np.mean([W@score(u,iw) for u in uu],axis=0)
    pool=W@score(np.mean(uu,axis=0),iw)
    for mode,old,new in (("individual_fixed_vs_local",base,np.mean([W@score(v,iw) for v in vv],axis=0)),
                          ("individual_fixed_vs_full",base,np.mean([W@score(v,iw) for v in rr],axis=0)),
                          ("old_pool_vs_local_pool",pool,W@score(np.mean(vv,axis=0),iw)),
                          ("individual_vs_old_pool",base,pool)):
        rows.append(dict(split=sp,comparison=mode,old=old[0],new=new[0],**ep.summary(100*(old-new)/old)))
with (OUT/"prior_secondary.csv").open("w",encoding="utf-8-sig",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
checks=[json.loads((TMP/f"{s}-localprior.json").read_bytes()) for s in b.SEEDS]
(OUT/"prior_secondary_verification.json").write_text(json.dumps(checks,indent=2))
