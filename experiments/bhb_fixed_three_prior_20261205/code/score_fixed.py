"""One forecast per case, matched patient draws and a single fixed 50% read budget."""
import csv,json,os,pickle,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4];os.chdir(ROOT)
sys.path.insert(0,str(HERE.parent/"bhb_unified_heads_20261205"))
from score_sources import pe,b,old,ep
TMP=ROOT/"tmp"/HERE.name;OUT=ROOT/"现在的研究工作"/"实验结果"/HERE.name
REV="bhb_cohort_revision_20261205";UNIFIED="bhb_unified_heads_20261205";LOCK="bhb_locked_reader_20261205"
def saved(f):
    with np.load(f) as data:return dict(data)
def rows(f):
    with f.open(encoding="utf-8-sig") as fp:return list(csv.DictReader(fp))
def write(name,data):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as fp:
        wr=csv.DictWriter(fp,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
def allocation(s,W):
    _,ix=np.unique(-s,return_inverse=True)
    mass=W@np.eye(ix.max()+1)[ix];before=mass.cumsum(1)-mass
    alloc=W*np.clip((.5-before)/mass.clip(1e-20),0,1)[:,ix]
    np.testing.assert_allclose(alloc.sum(1),.5,atol=1e-12)
    return alloc
def half(s,W,gain):
    return allocation(s,W)@gain-.5*(W@gain)

def selectors(sp,raw,extra,mask):
    result={}
    gp=b.old.gp_joint(torch.load(b.PRIV/"MTGP-B.pt",weights_only=True,map_location="cpu"))
    result["MTGP"]=np.array([b.report_value(r,gp) for r in raw])
    circ=[];eddi=[]
    for s in b.SEEDS:
        if sp=="dev":
            z=b.read(b.PROD/f"{s}-B-val-score_PRIVATE.gz");circ.append([z[b.old.casekey(r)]["value"] for r in raw])
            with np.load(b.PROD/f"{s}-EDDI_PRIVATE.npz") as z:
                lookup=dict(zip(map(tuple,z["val_keys"]),z["val"]));eddi.append([lookup[b.old.casekey(r)] for r in raw])
        else:
            circ.append(np.asarray(extra["CircuITS","B",s]["value"]));eddi.append(np.asarray(extra["EDDI",s]))
    def restrict(x):
        x=np.asarray(x)
        if x.shape[-1]==len(mask) and len(raw)!=len(mask):return x[...,mask]
        assert x.shape[-1]==len(raw);return x
    result["CircuITS"]=restrict(circ).mean(0);result["EDDI"]=restrict(eddi).mean(0)
    return result
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    _,val,*_=b.read(b.PRIV/"cases_PRIVATE.pgz");extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    arch={(r["split"],r["bench"]):r for r in rows(OUT.parent/REV/"retained_five_benches.csv")}
    old_pool={r["split"]:float(r["new"]) for r in rows(OUT.parent/REV/"prior_secondary.csv") if r["comparison"]=="individual_vs_old_pool"}
    cards=[];comps=[];anc=[];numeric=[];counts={}
    for sp in ("dev","outer"):
        a,_,am,_,WA=pe.case_data(sp,"A");bb,_,bm,y,W=pe.case_data(sp,"B")
        raw=[r for r in val if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else bb
        assert list(map(b.old.casekey,bb))==list(map(b.old.casekey,raw))
        counts[sp]={"A_patients":len({r["pid"] for r in a}),"B_patients":len({r["pid"] for r in bb}),"B_targets":len({r["target"] for r in bb}),"B_windows":len(bb)}
        z=saved(TMP/f"{sp}-fixed_PRIVATE.npz");c=saved(TMP/f"{sp}-circuit_PRIVATE.npz")
        parent=saved(TMP/f"{sp}-parent_PRIVATE.npz")
        gain=(z["blind"]-z["read"])[bm]
        current=dict(B1=WA@z["A"][am],B2=W@gain,B3=half(z["policy"][bm],W,gain),B4=W@z["brier"][bm],B5=W@z["energy"][bm],read_crps=W@z["read"][bm],blind_B=W@z["blind"][bm])
        np.testing.assert_allclose(current["B1"][0],old_pool[sp],atol=3e-7,rtol=0)
        np.testing.assert_allclose(z["brier"][bm],(z["risk"][bm]-(y>=3))**2,atol=2e-7,rtol=0)
        default=dict(current,B3=half(z["original_selector"][bm],W,gain),B4=W@z["base_brier"][bm],B5=W@z["base_energy"][bm])
        counts[sp]["M3_reallocated_weight"]=float(np.abs(allocation(z["policy"][bm],W[:1])-allocation(z["original_selector"][bm],W[:1])).sum()/2)
        refs={};ps=[];perseed=[]
        for s in b.SEEDS:
            ky=f"{s}-{sp}";base=saved(ROOT/"tmp"/UNIFIED/(ky+"-bridge_PRIVATE.npz"))
            m3=saved(ROOT/"tmp"/LOCK/(ky+"_PRIVATE.npz"));add=saved(ROOT/"tmp"/REV/(ky+"-follow_PRIVATE.npz"))
            oldgain=(base["blind"]-base["read"])[bm];ps.append(m3["policy"][bm])
            perseed.append(dict(B1=WA@base["A"][am],B2=W@oldgain,B3=half(ps[-1],W,oldgain),B4=W@add["brier"][bm],
                           B5=W@add["energy"][bm],read_crps=W@base["read"][bm],blind_B=W@base["blind"][bm]))
        prev={k:np.mean([r[k] for r in perseed],axis=0) for k in current}
        for k in ("B1","B2","B4","B5"):np.testing.assert_allclose(prev[k][0],float(arch[sp,k]["new"]),atol=2e-7)
        np.testing.assert_allclose(prev["B3"][0],float(arch[sp,"B3"]["previous"]),atol=2e-7)
        with (old.TMP/f"{sp}-controls_PRIVATE.pkl").open("rb") as f:archive,sup=pickle.load(f)
        select=selectors(sp,raw,extra,bm)
        for k in current:
            refs[k]={}
            for name in old.EXTERNAL:
                if k=="B3":curve=half(select[name],W,gain) if name in select else None
                else:curve=archive.get(k,{}).get(name,sup.get(name,{}).get({"B4":"brier","read_crps":"crps"}.get(k,k)))
                if curve is not None:refs[k][name]=curve
            if k in c:refs[k]["CircuITS pooled"]=(WA if k=="B1" else W)@c[k]
            if k=="B3":refs[k]["CircuITS pooled"]=refs[k]["CircuITS"]
            refs[k]["original pooled"]=default[k] if k=="B3" else (WA if k=="B1" else W)@parent[k]
        for k,v in current.items():
            high=k in ("B2","B3");sign=1 if high else -1
            controls={"prepool":prev[k],"M1_default":default[k],**refs[k]}
            if k=="B3":
                controls["prior_M3_scores_on_fixed_reader"]=half(np.mean(ps,axis=0),W,gain);controls["random"]=v*0
            for name,other in controls.items():
                comps.append(dict(split=sp,bench=k,control=name,**ep.summary(sign*(v-other))))
            if k=="B1":comps.append(dict(split=sp,bench="B1_percent",control="prepool",**ep.summary(100*(prev[k]-v)/prev[k])))
            if k in ("blind_B","read_crps"):
                anc.append(dict(split=sp,metric=k,current=v[0],previous=prev[k][0],**{name:curve[0] for name,curve in refs[k].items()}));continue
            r=dict(split=sp,bench=k,previous=prev[k][0],M1_default=default[k][0],fixed=v[0],
                   original=default[k][0] if k=="B3" else float(arch[sp,k]["original"]))
            for name in (*old.EXTERNAL,"CircuITS pooled","original pooled"):
                r[name]=refs[k][name][0] if name in refs[k] else ""
                if k!="B3" and name in old.EXTERNAL and name in refs[k]:
                    np.testing.assert_allclose(r[name],float(arch[sp,k][name]),atol=2e-7)
            cards.append(r)
        for j in range(2):
            numeric.append(dict(split=sp,scramble=(7101,9337)[j],fixed=W[0]@z["energy_replicates"][bm,j],
                                circuits_pooled=W[0]@c["energy"+str(j)]))
    # Give the supplemental B-forecast rows a common set of baseline columns.
    keys=list(dict.fromkeys(k for r in anc for k in r))
    write("read_crps.csv",[{k:r.get(k,"") for k in keys} for r in anc])
    write("five_benches.csv",cards);write("paired.csv",comps);write("energy_checks.csv",numeric)
    (OUT/"checks.json").write_text(json.dumps(dict(cohorts=counts,paired_bootstraps=4000,
      checked="archived three-seed pooled A, previous literal composition, matched baseline rows, Brier per case, exact budget in each bootstrap sample"),indent=2),encoding="utf8")
if __name__=="__main__":main()
