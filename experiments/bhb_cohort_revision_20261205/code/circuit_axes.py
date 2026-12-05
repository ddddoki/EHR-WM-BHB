"""Reproduce CircuITS energy and project the same draws on each evaluation axis."""
from pathlib import Path
import os,sys
import numpy as np
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[4];os.chdir(ROOT)
sys.path.insert(0,str(SRC.parent/"bhb_unified_heads_20261205"))
from score_sources import ep,b,pe
from circuit_law import uniforms
OUT=ROOT/"tmp"/SRC.name
def axes(l,r,t):
    def e(ax):return ((np.linalg.norm(l[:,ax]-t[ax],axis=-1)+np.linalg.norm(r[:,ax]-t[ax],axis=-1)-np.linalg.norm(l[:,ax]-r[:,ax],axis=-1))*.5).mean()
    return [e([j]) for j in range(4)]+[e([0,1,2]),e([0,1,2,3])]
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    _,val,*_=b.read(b.PRIV/"cases_PRIVATE.pgz");extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    for sp in ("dev","outer"):
        keys,_,mask,y,w=pe.case_data(sp,"B")
        rows=[r for r in val if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else keys
        assert list(map(b.old.casekey,keys))==list(map(b.old.casekey,rows))
        for seed in b.SEEDS:
            u=uniforms(seed);out=[]
            for law,r in zip(ep.circuit_params(rows,seed),rows,strict=True):
                def coords(draw):
                    z=law.mu[1]+law.sd[1]*draw[:,0]
                    return np.column_stack(((draw[:,1:]*law.sd[2:]+law.mu[2:])/b.SD[2:],np.log(np.logaddexp(0,z).clip(1e-300))/b.SD[1]))
                target=np.r_[r["px"]/b.SD[2:],np.log(r["y"])/b.SD[1]]
                out.append(axes(coords(law.sample(u[:,:9])),coords(law.sample(u[:,9:])),target))
            a=np.array(out)
            if sp=="dev":
                mp=b.read(b.PROD/f"{seed}-B-val-score_PRIVATE.gz");gold=[mp[b.old.casekey(r)]["energy4"] for r in rows]
            else:gold=extra["CircuITS","B",seed]["B5"][mask]
            np.testing.assert_allclose(a[:,-1],gold,atol=2e-5)
            np.save(OUT/f"{seed}-{sp}-axes_PRIVATE.npy",a)
if __name__=="__main__":main()
