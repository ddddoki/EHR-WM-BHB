"""Exact global and within-horizon half budgets on one frozen reader and paired intervals."""
from pathlib import Path
import csv,os,json,sys
import numpy as np
SRC=Path(__file__).resolve().parent;ROOT=SRC.parents[4];os.chdir(ROOT)
sys.path.insert(0,str(SRC.parent/"bhb_unified_heads_20261205"))
from score_sources import pe,b,old,ep,module
from stratified import allocated
scoring=module("cohort_revision_scoring",SRC/"score_revision.py")
rows,write,saved=scoring.rows,scoring.write,scoring.saved
TMP=ROOT/"tmp"/SRC.name;OUT=ROOT/"现在的研究工作"/"实验结果"/SRC.name
LAST="bhb_locked_reader_20261205";OLD="bhb_unified_heads_20261205"
ext={(r["split"],r["bench"]):r for r in rows(OUT.parent/LAST/"five_benches.csv")}
def main():
    tables=[];pairs=[];rdrows=[];axes=[];aud=[]
    for s in b.SEEDS:aud.append(json.loads((TMP/f"{s}-follow.json").read_bytes()))
    train,val,*_=b.read(b.PRIV/"cases_PRIVATE.pgz");train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    wtr=b.sc.patient_weights(train);wtr/=wtr.sum();extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    from score_policy import policy_scores
    import pickle
    for sp in ("dev","outer"):
        _,_,am,_,aw=pe.case_data(sp,"A");keys,_,bm,y,W=pe.case_data(sp,"B")
        def src(s):return saved(ROOT/"tmp"/OLD/f"{s}-{sp}-bridge_PRIVATE.npz")
        raw=[r for r in val if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else keys
        policies=policy_scores(sp,keys,W,extra,raw,train,None,bm,src)
        with (old.TMP/f"{sp}-controls_PRIVATE.pkl").open("rb") as f:archive,sup=pickle.load(f)
        preds={n:{} for n in ("follow","previous","M1")};axes_seed=[]
        for s in b.SEEDS:
            z=saved(TMP/f"{s}-{sp}-follow_PRIVATE.npz");p=saved(ROOT/"tmp"/LAST/f"{s}-{sp}_PRIVATE.npz");r=src(s)
            gain=(r["blind"]-r["read"])[bm];late=z["late"][bm]
            np.testing.assert_array_equal(late,np.array([round((k["t"]-k["ps"])*3600)>10800 for k in raw]))
            rule=allocated(z["score"][bm],W,late)@gain-.5*(W@gain)
            for n,values,pol in (("follow",z,rule),("previous",p,pe.policy(p["policy"][bm],r["train_policy"],wtr,W,gain)["B3_50"]),
                    ("M1",r,pe.policy(r["policy"][bm],r["train_policy"],wtr,W,gain)["B3_50"])):
                metric=dict(B1=aw@r["A"][am],B2=W@(r["blind"]-values["read"])[bm],B3=pol,
                           B4=W@values["brier"][bm],B5=W@values["energy"][bm],read_crps=W@values["read"][bm])
                for k,v in metric.items():preds[n].setdefault(k,[]).append(v)
            circ=np.load(TMP/f"{s}-{sp}-axes_PRIVATE.npy")
            for j,name in enumerate(("Na","Cl","bicarbonate_related","log_BHB","panel3","joint4")):
                axes.append(dict(split=sp,seed=s,axis=name,model="retained_M1_plus_M5",score=W[0]@z["axes"][bm,j]))
                axes.append(dict(split=sp,seed=s,axis=name,model="CircuITS",score=W[0]@circ[:,j]))
        curves={n:{k:np.mean(v,axis=0) for k,v in q.items()} for n,q in preds.items()}
        for k,v in curves["follow"].items():
            sign=1 if k in ("B2","B3") else -1
            last=curves["previous"][k];base=curves["M1"][k]
            for n,other in (("previous",last),("M1",base)):pairs.append(dict(split=sp,metric=k,control=n,**ep.summary(sign*(v-other))))
            r=dict(split=sp,bench=k,M1=base[0],previous=last[0],new=v[0],original=float(ext[sp,k]["original"]) if k!="read_crps" else "")
            for name in old.EXTERNAL:
                rv=policies[name][0]["B3_50"] if k=="B3" and name in policies else archive.get(k,{}).get(name,sup.get(name,{}).get({"B4":"brier","read_crps":"crps"}.get(k,k))) if k!="B3" else None
                r[name]=rv[0] if rv is not None else ""
                if rv is not None:pairs.append(dict(split=sp,metric=k,control=name,**ep.summary(sign*(v-rv))))
            if k=="read_crps":rdrows.append(r)
            else:
                np.testing.assert_allclose(last[0],float(ext[sp,k]["new"]),atol=2e-7)
                tables.append(r)
    write("retained_five_benches.csv",tables);write("retained_paired.csv",pairs);write("retained_read_crps.csv",rdrows);write("retained_joint_axes.csv",axes)
    (OUT/"retained_verification.json").write_text(json.dumps(aud,indent=2))
if __name__=="__main__":main()
