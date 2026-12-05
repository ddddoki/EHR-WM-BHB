"""Quantify between-cohort contrasts for the frozen previous round."""
from pathlib import Path
import os,sys,json
import numpy as np
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[4]; os.chdir(ROOT)
sys.path[:0]=[str(SRC.parent/"bhb_locked_reader_20261205"),str(SRC.parent/"bhb_unified_heads_20261205")]
from score_sources import pe,b
from score_sources import module
held=module("locked_diagnostics",SRC.parent/"bhb_locked_reader_20261205"/"diagnostics.py").held
OUT=ROOT/"现在的研究工作"/"实验结果"/SRC.name
def run():
    OUT.mkdir(exist_ok=True,parents=True)
    records={}
    for sp in ("dev","outer"):
        rows,dat,mask,y,W=pe.case_data(sp,"B");w=W[0]
        q=dat["q"][mask].astype(float);lag=np.rint((q[:,0]-q[:,1])*43200)/3600
        out={}
        for s in b.SEEDS:
            with np.load(ROOT/"tmp"/"bhb_locked_reader_20261205"/f"{s}-{sp}_PRIVATE.npz") as z:
                gain=(z["blind"]-z["read"])[mask];loss=z["brier"][mask]
                pick=held(z["policy"][mask],w)
                risk=np.where(y>=3,1-np.sqrt(loss),np.sqrt(loss))
                for name,indices in (("all",np.ones(len(y),bool)),("high",y>=3),("low",y<3),("near",lag<=3),("far",lag>3)):
                    mass=w@indices
                    if not mass:continue
                    sub=w*indices/mass
                    def add(k,a):out.setdefault(name,{}).setdefault(k,[]).append(float(a))
                    for key,num in dict(mass=mass,patients=len({r["pid"] for yes,r in zip(indices,rows) if yes}),hours=sub@lag,
                                blind_crps=sub@z["blind"][mask],read_crps=sub@z["read"][mask],gain=sub@gain,Brier=sub@loss,
                                observed=sub@(y>=3),predicted=sub@risk,selected=sub@pick,B3_contribution=mass*((sub*(pick-.5))@gain)).items():add(key,num)
        records[sp]={g:{k:np.mean(v) for k,v in row.items()} for g,row in out.items()}
    # Symmetric decomposition in prevalence and conditional means, additive for B2/B4.
    de,ot=records["dev"],records["outer"];result={}
    for k in ("gain","Brier"):
        mix=sum((ot[g]["mass"]-de[g]["mass"])*(ot[g][k]+de[g][k])/2 for g in ("high","low"))
        within=sum((ot[g]["mass"]+de[g]["mass"])*(ot[g][k]-de[g][k])/2 for g in ("high","low"))
        total=ot["all"][k]-de["all"][k]
        np.testing.assert_allclose(mix+within,total)
        result[k]=dict(outer_minus_dev=total,mix=mix,within=within)
    (OUT/"cohort_diagnostics.json").write_text(json.dumps(dict(cohorts=records,decomposition=result),indent=2),encoding="utf8")
    print(json.dumps(dict(decomposition=result,groups={sp:{g:[round(r[k],4) for k in ("mass","gain","Brier","B3_contribution")] for g,r in rr.items()} for sp,rr in records.items()})))
if __name__=="__main__":run()
