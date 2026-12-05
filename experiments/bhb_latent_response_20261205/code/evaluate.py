"""Score frozen predictions against identical baseline rows and patient bootstrap draws."""
import csv
import importlib.util
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("shared_eval",HERE.parent/"bhb_shared_stages_20261205"/"evaluate.py")
shared=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
pe,old,b=shared.pe,shared.old,shared.b
TMP=Path("tmp")/HERE.name
OUT=pe.ep.ROOT/HERE.name
OLD_ROBUST="bhb_robust_panel_20261205"
LAST="bhb_conditional_pool_20261205"
MODELS=("parent","previous_stage5","previous_robust","last_round","anchor","M2","M2_M4","joint_parent_policy",
        "last_policy_here","fixed_policy","revised")
METRICS=("read_crps","B1","B2","B3","B4","B5","B3_50")
points=[];pairs=[];seeds=[];budgets=[];primary=[]
checks=[]


def saved(path):
    with np.load(path) as z:return dict(z)


def load(model,seed,split):
    if model in MODELS[:2]:
        level=0 if model=="parent" else 5
        return saved(shared.TMP/f"{seed}-{split}-{level}_PRIVATE.npz")
    if model=="previous_robust":
        z=saved(Path("tmp")/OLD_ROBUST/f"{seed}-{split}-5_PRIVATE.npz")
        z["policy"]=z.pop("new_policy")
        z["train_policy"]=z.pop("new_train_policy")
        return z
    if model=="last_round":
        z=saved(Path("tmp")/LAST/f"{seed}-{split}-5_PRIVATE.npz")
        z["policy"]=z.pop("new_policy");z["train_policy"]=z.pop("new_train_policy")
        return z
    level={"anchor":1,"M2":2,"M2_M4":4,"joint_parent_policy":5,"last_policy_here":5,"fixed_policy":5,"revised":5}[model]
    z=saved(TMP/f"{seed}-{split}-{level}_PRIVATE.npz")
    if model in ("fixed_policy","revised"):
        stem="fixed" if model=="fixed_policy" else "new"
        z.update(policy=z[stem+"_policy"],train_policy=z[stem+"_train_policy"])
    if model=="last_policy_here":
        other=load("last_round",seed,split)
        z.update(policy=other["policy"],train_policy=other["train_policy"])
    for k in ("fixed_policy","fixed_train_policy","new_policy","new_train_policy"):z.pop(k,None)
    return z


def read_table(path):
    with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def evaluate(sp,train,dev,extra):
    _,_,A,ya,WA=pe.case_data(sp,"A")
    cases,dt,B,y,W=pe.case_data(sp,"B")
    all_y=b.sc.cat("inner_validation","B")[1]["y"] if sp=="dev" else np.array([r["y"] for r in b.outer_rows()["B"]])
    rows=[r for r in dev if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else cases
    assert list(map(b.old.casekey,rows))==list(map(b.old.casekey,cases))
    panel=dt["panel"][B];wt=b.sc.patient_weights(train);wt=wt/wt.sum()
    with (old.TMP/f"{sp}-controls_PRIVATE.pkl").open("rb") as f:controls,_=pickle.load(f)
    curves={m:{k:v[m] for k,v in controls.items() if m in v and k in ("B1","B2","B4","B5","read_crps")} for m in old.EXTERNAL}
    for model in MODELS:
        by={}
        for seed in b.SEEDS:
            z=load(model,seed,sp)
            a=z if "A_w" in z else load("parent",seed,sp)
            ac=pe.continuous({k:a["A_"+k] for k in "wms"},ya,A)
            az={k:v[B] for k,v in z.items() if not k.startswith("A_") and k!="train_policy"}
            pre,read=[b.old.dist(az,k,y) for k in ("blind","read")]
            gain=pre["crps"]-read["crps"]
            if az["L"].ndim==3:es=b.joint_score(az,y,panel)
            else:
                law=b.old.joint_arrays(*(az[k] for k in ("pi","xm","L","m","beta","sd")))
                es=b.old.score_joint(law,y,panel,b.SD)["energy4"]
            result={"B1":WA@ac["crps"],"B2":W@gain,"B4":W@read["brier"],"B5":W@es,
                    "read_crps":W@read["crps"],"blind_crps":W@pre["crps"],"MAE":W@read["mae"],
                    "coverage90":W@read["coverage90"],"width90":W@read["width90"]}
            result.update(pe.policy(az["policy"],z["train_policy"],wt,W,gain))
            for k,v in result.items():
                by.setdefault(k,[]).append(v)
                seeds.append(dict(split=sp,model=model,metric=k,seed=seed,value=v[0]))
        curves[model]={k:np.mean(v,axis=0) for k,v in by.items()}
    policies=old.policy_scores(sp,cases,W,extra,rows,train,all_y,B,lambda s:load("revised",s,sp))
    for name,(c,_) in policies.items():
        if name=="backend":
            for k in ("B3","B3_50"):np.testing.assert_allclose(c[k],curves["revised"][k],atol=1e-10)
        if name in ("EDDI","MTGP","CircuITS"):
            for k in ("B3","B3_50"):curves[name][k]=c[k]
        for k in (0,.25,.5,.75,1,"AUIC"):
            budgets.append(dict(split=sp,selector=name,budget=str(k),**pe.ep.summary(c[k])))
    for metric in METRICS:
        for method,archive in (("parent","parent"),("previous_stage5","stage5")):
            gold=next(float(r["value"]) for r in read_table(shared.OUT/"scores.csv") if r["split"]==sp and r["model"]==archive and r["metric"]==metric)
            error=abs(curves[method][metric][0]-gold)
            assert error<2e-7,(method,metric,error)
            checks.append(error)
    for metric in METRICS:
        gold=next(float(r["value"]) for r in read_table(pe.ep.ROOT/OLD_ROBUST/"scores.csv")
                  if r["split"]==sp and r["model"]=="revised" and r["metric"]==metric)
        error=abs(gold-curves["previous_robust"][metric][0])
        assert error<2e-7,(sp,metric,error)
        checks.append(error)
    for metric in METRICS:
        gold=next(float(r["value"]) for r in read_table(pe.ep.ROOT/LAST/"scores.csv")
                  if r["split"]==sp and r["model"]=="revised" and r["metric"]==metric)
        error=abs(gold-curves["last_round"][metric][0])
        assert error<2e-7,(sp,metric,error)
        checks.append(error)
    for metric in ("B2","B4","read_crps","B3","B3_50"):
        for left,right in (("M2_M4","joint_parent_policy"),("parent","anchor")):
            np.testing.assert_allclose(curves[left][metric],curves[right][metric],atol=2e-7,rtol=0)
    for metric in ("B1","blind_crps"):
        np.testing.assert_allclose(curves["revised"][metric],curves["parent"][metric],atol=1e-10,rtol=0)
    np.testing.assert_allclose(curves["revised"]["B2"]-curves["parent"]["B2"],
                               curves["parent"]["read_crps"]-curves["revised"]["read_crps"],atol=1e-10)
    for m,vals in curves.items():
        for k,v in vals.items():points.append(dict(split=sp,model=m,metric=k,**pe.ep.summary(v)))
    targets=[("anchor","parent"),("M2","parent"),("M2_M4","M2"),("joint_parent_policy","M2_M4"),
             ("fixed_policy","joint_parent_policy"),("last_policy_here","joint_parent_policy")]
    targets+=[("revised",m) for m in ("parent","previous_stage5","previous_robust","last_round","anchor",
                                      "joint_parent_policy","last_policy_here","fixed_policy",*old.EXTERNAL)]
    for m,base in targets:
        for k in sorted(set(curves[m]) & set(curves[base])):
            if k in ("width90","coverage90","read_rate"):continue
            dv=(1 if k in ("B2","B3","B3_50") else -1)*(curves[m][k]-curves[base][k])
            pairs.append(dict(split=sp,model=m,control=base,metric=k,**pe.ep.summary(dv)))
    family=[]
    for base in ("MTGP","NCDSSM-NL"):
        dv=curves[base]["read_crps"]-curves["revised"]["read_crps"]
        pv=(1+(abs(dv[1:]-dv[0])>=abs(dv[0])).sum())/len(dv)
        family.append((pv,base,dv))
    adj=0.
    for j,(pv,base,dv) in enumerate(sorted(family,key=lambda result:result[0])):
        adj=max(adj,min(1.,(2-j)*pv))
        primary.append(dict(split=sp,control=base,**pe.ep.summary(dv),p=pv,holm=adj))
    print("evaluated",sp,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    train,dev,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    for sp in ("dev","outer"):evaluate(sp,train,dev,extra)
    for file,rows in (("scores.csv",points),("paired.csv",pairs),("seeds.csv",seeds),("budgets.csv",budgets),("primary.csv",primary)):
        with (OUT/file).open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (OUT/"verification.json").write_text(json.dumps(dict(parent_and_previous_cells=len(checks),max_error=max(checks),
        bootstrap_draws=4000,seeds=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]),indent=2))
