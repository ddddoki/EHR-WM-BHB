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
PREVIOUS="bhb_latent_response_20261205"
MODELS=("parent","previous_candidate","anchor","M1","M2","M4_fixed","revised")
gaps=[]
METRICS=("read_crps","B1","B2","B3","B4","B5","B3_50")
points=[];pairs=[];seeds=[];budgets=[];primary=[]
checks=[]


def saved(path):
    with np.load(path) as z:return dict(z)


def load(model,seed,split):
    if model=="parent":
        return saved(shared.TMP/f"{seed}-{split}-0_PRIVATE.npz")
    if model in ("previous_candidate","anchor"):
        level=1 if model=="anchor" else 5
        z=saved(Path("tmp")/PREVIOUS/f"{seed}-{split}-{level}_PRIVATE.npz")
        if level==5:
            z.update(policy=z["new_policy"],train_policy=z["new_train_policy"])
            for k in ("fixed_policy","fixed_train_policy","new_policy","new_train_policy"):z.pop(k)
        return z
    level={"M1":1,"M2":2,"M4_fixed":3,"revised":4}[model]
    return saved(TMP/f"{seed}-{split}-{level}_PRIVATE.npz")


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
    historical=read_table(pe.ep.ROOT/PREVIOUS/"scores.csv")
    for method,archive in (("parent","parent"),("anchor","anchor"),("previous_candidate","revised")):
        for k in METRICS:
            gold=next(float(r["value"]) for r in historical if r["split"]==sp and r["model"]==archive and r["metric"]==k)
            error=abs(curves[method][k][0]-gold)
            assert error<2e-7,(sp,k,method,error)
            checks.append(error)
    for k in ("B2","B3","B3_50","B4","B5","read_crps","blind_crps"):
        np.testing.assert_allclose(curves["M1"][k],curves["anchor"][k],atol=2e-7,rtol=0)
    for m in ("M2","M4_fixed","revised"):
        np.testing.assert_allclose(curves[m]["B1"],curves["M1"]["B1"],atol=1e-12)
        np.testing.assert_allclose(curves[m]["B2"]-curves["anchor"]["B2"],
                                   curves["anchor"]["read_crps"]-curves[m]["read_crps"],atol=2e-7)
    for m,vals in curves.items():
        for k,v in vals.items():points.append(dict(split=sp,model=m,metric=k,**pe.ep.summary(v)))
    targets=[("M1","anchor"),("M2","M1"),("M4_fixed","M2")]
    targets+=[("revised",c) for c in ("parent","anchor","previous_candidate","M2","M4_fixed",*old.EXTERNAL)]
    for m,base in targets:
        for k in sorted(set(curves[m]) & set(curves[base])):
            if k in ("width90","coverage90","read_rate"):continue
            dv=(1 if k in ("B2","B3","B3_50") else -1)*(curves[m][k]-curves[base][k])
            pairs.append(dict(split=sp,model=m,control=base,metric=k,**pe.ep.summary(dv)))
    family=[]
    for base,metric in (("MTGP","read_crps"),("GRU-D","B4")):
        for model in ("anchor","previous_candidate","M1","M2","M4_fixed","revised"):
            gap=curves[model][metric]-curves[base][metric]
            reduction=curves["anchor"][metric]-curves[model][metric]
            gaps.append(dict(split=sp,model=model,metric=metric,baseline=base,
                             baseline_score=curves[base][metric][0],model_score=curves[model][metric][0],
                             **{"gap_"+k:v for k,v in pe.ep.summary(gap).items()},
                             **{"reduction_"+k:v for k,v in pe.ep.summary(reduction).items()}))
        dv=curves[base][metric]-curves["revised"][metric]
        pv=(1+(abs(dv[1:]-dv[0])>=abs(dv[0])).sum())/len(dv)
        family.append((pv,base,metric,dv))
    adj=0.
    for j,(pv,base,metric,dv) in enumerate(sorted(family,key=lambda v:v[0])):
        adj=max(adj,min(1.,(2-j)*pv))
        primary.append(dict(split=sp,metric=metric,control=base,**pe.ep.summary(dv),p=pv,holm=adj))
    print("evaluated",sp,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    train,dev,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    for sp in ("dev","outer"):evaluate(sp,train,dev,extra)
    for file,rows in (("scores.csv",points),("paired.csv",pairs),("seeds.csv",seeds),("budgets.csv",budgets),("primary.csv",primary),("baseline_gaps.csv",gaps)):
        with (OUT/file).open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (OUT/"verification.json").write_text(json.dumps(dict(parent_and_previous_cells=len(checks),max_error=max(checks),
        bootstrap_draws=4000,seeds=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]),indent=2))
