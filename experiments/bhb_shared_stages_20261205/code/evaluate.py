"""Score the cumulative stages and the external comparators on the original bootstrap draws."""
import csv
import importlib.util
import json
import pickle
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"bhb_parent_addons_20261205"
spec=importlib.util.spec_from_file_location("parent_evaluation",OLD/"evaluate.py")
pe=importlib.util.module_from_spec(spec);spec.loader.exec_module(pe)
old=pe.previous;b=pe.b
TMP=Path("tmp")/HERE.name
OUT=pe.ep.ROOT/HERE.name
points=[];pairs=[];seeds=[];budgets=[];primary=[];checks=[]
HIGH={"B2","B3","B3_50"}


def table(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def evaluate(sp,train,dev,extra,gold):
    _,_,A,ya,WA=pe.case_data(sp,"A")
    keys,dt,B,y,W=pe.case_data(sp,"B")
    all_y=b.sc.cat("inner_validation","B")[1]["y"] if sp=="dev" else np.array([r["y"] for r in b.outer_rows()["B"]])
    rows=[r for r in dev if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else keys
    assert list(map(b.old.casekey,rows))==list(map(b.old.casekey,keys))
    panel=dt["panel"][B];wt=b.sc.patient_weights(train);wt=wt/wt.sum()
    with (old.TMP/f"{sp}-controls_PRIVATE.pkl").open("rb") as file:baseline,_=pickle.load(file)
    curves={m:{k:v[m] for k,v in baseline.items() if m in v and k in ("B1","B2","B4","B5","read_crps")} for m in old.EXTERNAL}
    for level in range(6):
        name="parent" if level==0 else f"stage{level}"
        byseed={}
        def load(seed):
            with np.load(TMP/f"{seed}-{sp}-{level}_PRIVATE.npz") as f:return dict(f)
        for seed in b.SEEDS:
            z=load(seed)
            az={k:z["A_"+k] for k in "wms"}
            prior=pe.continuous(az,ya,A)
            zz={k:v[B] for k,v in z.items() if k!="train_policy" and not k.startswith("A_")}
            blind,read=[b.old.dist(zz,k,y) for k in ("blind","read")]
            gain=blind["crps"]-read["crps"]
            vals={"B1":WA@prior["crps"],"B2":W@gain,"B4":W@read["brier"],"B5":W@b.joint_score(zz,y,panel),
                  "blind_crps":W@blind["crps"],"read_crps":W@read["crps"],"MAE":W@read["mae"],
                  "coverage90":W@read["coverage90"],"width90":W@read["width90"]}
            vals.update(pe.policy(zz["policy"],z["train_policy"],wt,W,gain))
            for k,v in vals.items():
                byseed.setdefault(k,[]).append(v);seeds.append(dict(split=sp,model=name,metric=k,seed=seed,value=v[0]))
        curves[name]={k:np.mean(v,axis=0) for k,v in byseed.items()}
        if level==5:
            policies=old.policy_scores(sp,keys,W,extra,rows,train,all_y,B,load)
            for rule,(c,_) in policies.items():
                if rule=="backend":
                    for k in ("B3","B3_50"):np.testing.assert_allclose(c[k],curves[name][k],atol=1e-10)
                if rule in ("EDDI","MTGP","CircuITS"):
                    for k in ("B3","B3_50"):curves[rule][k]=c[k]
                for k in (0,.25,.5,.75,1,"AUIC"):
                    budgets.append(dict(split=sp,selector=rule,budget=str(k),**pe.ep.summary(c[k])))
    for k in ("B1","B2","B3","B3_50","B4","B5","read_crps"):
        e=abs(curves["parent"][k][0]-gold[sp,k]);assert e<2e-7,(sp,k,e);checks.append(e)
    for model,results in curves.items():
        for k,v in results.items():
            points.append(dict(split=sp,model=model,metric=k,**pe.ep.summary(v)))
    targets=[(f"stage{i}","parent" if i==1 else f"stage{i-1}") for i in range(1,6)]+[("stage5",c) for c in ("parent",*old.EXTERNAL)]
    for model,control in targets:
        for k in sorted(set(curves[model])&set(curves[control])):
            if k in ("read_rate","coverage90","width90"):continue
            diff=(1 if k in HIGH else -1)*(curves[model][k]-curves[control][k])
            pairs.append(dict(split=sp,model=model,control=control,metric=k,**pe.ep.summary(diff)))
    family=[]
    for c in ("MTGP","NCDSSM-NL"):
        diff=curves[c]["read_crps"]-curves["stage5"]["read_crps"]; est=diff[0]
        pv=(1+(abs(diff[1:]-est)>=abs(est)).sum())/len(diff);family.append((float(pv),c,diff))
    adj=0.
    for i,(pv,c,diff) in enumerate(sorted(family,key=lambda x:x[0])):
        adj=max(adj,min(1,(2-i)*pv));primary.append(dict(split=sp,control=c,**pe.ep.summary(diff),p=pv,holm=adj))


if __name__=="__main__":
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    train,dev,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    with (pe.ep.ROOT/"bhb_six_revision_20261205"/"scores.csv").open(encoding="utf-8-sig") as file:
        gold={(r["split"],r["metric"]):float(r["value"]) for r in csv.DictReader(file) if r["model"]=="main"}
    for sp in ("dev","outer"):evaluate(sp,train,dev,b.read(b.TMP/"outer-extra_PRIVATE.gz"),gold)
    for f,rows in (("scores.csv",points),("paired.csv",pairs),("seeds.csv",seeds),("budgets.csv",budgets),("primary.csv",primary)):table(f,rows)
    (OUT/"verification.json").write_text(json.dumps(dict(parent_cells=len(checks),max_error=max(checks),draws=4000,
        seeds=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]),indent=2))
