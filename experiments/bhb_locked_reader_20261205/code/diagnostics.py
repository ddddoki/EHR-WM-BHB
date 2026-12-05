"""Aggregate retrospective diagnostics for the preceding four add-ons."""
from pathlib import Path
import json
import sys
import os
import numpy as np
SRC=Path(__file__).resolve().parent
OLD=SRC.parent/"bhb_unified_heads_20261205"
sys.path.insert(0,str(OLD))
from score_sources import pe,b
ROOT=SRC.parents[4];os.chdir(ROOT)
TMP=ROOT/"tmp"/OLD.name
OUT=ROOT/"现在的研究工作"/"实验结果"/SRC.name
def held(score,w):
    _,ix=np.unique(-score,return_inverse=True)
    mass=np.bincount(ix,weights=w)
    return np.clip((.5-np.cumsum(mass)+mass)/mass,0,1)[ix]
def main():
    OUT.mkdir(exist_ok=True,parents=True);parts={}
    for sp in ("dev","outer"):
        rows,_,m,y,W=pe.case_data(sp,"B");w=W[0]
        cases=[]
        for seed in b.SEEDS:
            def pred(tag):
                with np.load(TMP/f"{seed}-{sp}-{tag}_PRIVATE.npz") as z:return {k:z[k][m] for k in ("read","blind","policy","risk","brier","energy","njNLL")}
            a=pred("bridge");m2=pred("M2");m3=pred("bridge_M3");m4=pred("M4");m5=pred("M5")
            h0=held(a["policy"],w);h3=held(m3["policy"],w)
            np.testing.assert_allclose([w@h0,w@h3],.5)
            up=(h3-h0).clip(0);dn=(h0-h3).clip(0);g=a["blind"]-a["read"]
            res=dict(m2_read_loss_increase=float(w@(m2["read"]-a["read"])),m3_budget_swapped=float(w@up),
                     m3_gained_from_entrants=float((w*up)@g),m3_removed_gain=float((w*dn)@g),
                     m5_energy_increase=float(w@(m5["energy"]-a["energy"])),m5_njNLL_increase=float(w@(m5["njNLL"]-a["njNLL"])))
            for name,mask in (("high",y>=3),("low",y<3)):
                ww=b.sc.patient_weights([r for r,i in zip(rows,mask) if i]);ww=ww/ww.sum()
                for tag,z in (("default",a),("old_M4",m4)):res[name+"_"+tag+"_Brier"]=float(ww@z["brier"][mask])
            cases.append(res)
        parts[sp]={key:float(np.mean([r[key] for r in cases])) for key in cases[0]}
    (OUT/"previous_diagnostics.json").write_text(json.dumps(parts,indent=2),encoding="utf8")
    print(json.dumps(parts,indent=2))
if __name__=="__main__":main()
