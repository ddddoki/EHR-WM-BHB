"""Patient-paired five-benchmark evaluation and original-metric baseline comparisons."""
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from score_sources import pe,b,old,ep,TMP,OUT,predictions,ev
from score_policy import policy_scores
MODELS=("parent","anchor","last","bridge","M2","M4","M5","M24","M245","linear2","linear4","linear5","bridge_value","bridge_M3","M245_value","M245_M3","selected")
HIGH={"B2","B3","B3_50","AUROC","AP","BrierSkill","CRPSS"}
NAMES={"parent":"原主模型","anchor":"保留的 anchor","last":"上轮 M2 + M4","bridge":"统一 M1 + 默认读出",
       "M2":"M1 + M2","M4":"M1 + M4","M5":"M1 + M5","M24":"M1 + M2 + M4","M245":"M1 + M2 + M4 + M5",
       "bridge_M3":"M1 + M3","M245_M3":"M1–M5 全模块","selected":"训练折外选择版"}
def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def calc(sp,train,val,extra,check):
    acases,adt,am,_,wa=pe.case_data(sp,"A")
    cases,dt,bm,y,w=pe.case_data(sp,"B")
    full={t:b.sc.cat("inner_validation",t)[1]["y"] if sp=="dev" else np.array([r["y"] for r in b.outer_rows()[t]]) for t in "AB"}
    # Exact recorded labels for both cohorts.
    if sp=="dev":
        for t in "AB":full[t]=np.array([r["y"] for r in val if r["task"]==t and r["arm"]=="blind"])
    assert np.allclose(y,full["B"][bm],rtol=1e-7)
    rows=[r for r in val if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else cases
    assert list(map(b.old.casekey,rows))==list(map(b.old.casekey,cases))
    wt=b.sc.patient_weights(train);wt=wt/wt.sum()
    with (old.TMP/f"{sp}-controls_PRIVATE.pkl").open("rb") as f:archive,sup=pickle.load(f)
    curves={m:{k:v[m] for k,v in archive.items() if m in v and k in ("B1","B2","B4","B5","read_crps")} for m in old.EXTERNAL}
    for m in (*old.EXTERNAL,"Training marginal"):
        if m in sup:
            cc=curves.setdefault(m,{})
            for k,v in sup[m].items():
                name={"crps":"read_crps","brier":"B4"}.get(k,k)
                if name not in cc:cc[name]=v
    train_y=np.array([r["y"] for r in train]);sd=np.sqrt(wt@(train_y-wt@train_y)**2)
    ds={};seeds=[];budgets=[];strata=[];subsets=[]
    def in_group(rows,select):
        rr=[r for r,yes in zip(rows,select) if yes]
        if not rr:return None,0
        v=b.sc.patient_weights(rr)
        return v/v.sum(),len({r["pid"] for r in rr})
    if sp=="dev":
        with np.load("tmp/bhb_sparse_routing5_20261204/inner_validation-A-meta_PRIVATE.npz") as meta:draws=meta["draw"][am]
    else:draws=adt["draw"][am]
    count=np.array([len(np.unique(row[row>0])) for row in draws])
    agroups={"natural":np.array([r["mode"]=="natural" for r in acases]),"masked":np.array([r["mode"]=="mask" for r in acases])}
    agroups.update({name:select for name,select in zip(("0 draws","1 draw","2 draws","3+ draws"),(count==0,count==1,count==2,count>=3))})
    for model in (("parent","anchor","last") if check else MODELS):
        bag=defaultdict(list);ds[model]={}
        for seed in b.SEEDS:
            z=predictions(seed,sp,model,full["A"],full["B"],dt["panel"])
            ds[model][seed]=z
            blind,read=z["blind"][bm],z["read"][bm];gain=blind-read
            r={"B1":wa@z["A"][am],"B2":w@gain,"B4":w@z["brier"][bm],"B5":w@z["energy"][bm],"read_crps":w@read,"blind_crps":w@blind}
            r.update(pe.policy(z["policy"][bm],z["train_policy"],wt,w,gain))
            for k in ("mae","mean_square","coverage90","width90","wis","njNLL","mNLL"):
                if k in z:r[k]=w@z[k][bm]
            r.update(ep.rank_scores(z["risk"][bm],(y>=3).astype(float),w))
            r["sMAE"]=r["mae"]/sd
            for k,v in r.items():
                assert np.isfinite(v[0]),(k,model)
                bag[k].append(v);seeds.append(dict(split=sp,model=model,seed=seed,metric=k,score=v[0]))
            for label,ix in (("high",y>=3),("low",y<3)):
                weight,_=in_group(cases,ix)
                strata.append(dict(split=sp,model=model,seed=seed,stratum=label,patients=len({r["pid"] for r,ok in zip(cases,ix) if ok}),
                              risk=weight@z["risk"][bm][ix],Brier=weight@z["brier"][bm][ix],read_crps=weight@read[ix]))
            for label,select in agroups.items():
                weight,n=in_group(acases,select)
                if n:subsets.append(dict(split=sp,model=model,seed=seed,stratum=label,patients=n,B1=weight@z["A"][am][select]))
        curves[model]={k:np.mean(v,axis=0) for k,v in bag.items()}
    backends=("anchor",) if check else ("anchor","bridge_M3","M245_M3","selected")
    for model in backends:
        policies=policy_scores(sp,cases,w,extra,rows,train,full["B"],bm,lambda seed:ds[model][seed])
        for rule,(cc,_) in policies.items():
            if rule=="backend":
                for k in ("B3","B3_50"):np.testing.assert_allclose(cc[k],curves[model][k],atol=1e-10)
            if (model=="M245_M3" or check) and rule in ("MTGP","CircuITS","EDDI"):
                for k in ("B3","B3_50","AUIC"):curves[rule][k]=cc[k]
            for k in (0,.25,.5,.75,1,"AUIC","B3","B3_50"):budgets.append(dict(split=sp,backend=model,selector=rule,budget=k,**ep.summary(cc[k])))
    gold=ev.read_table(ep.ROOT/"bhb_error_strata_20261205"/"scores.csv")
    for model,ref in (("anchor","anchor"),("parent","parent"),("last","revised")):
        for k in ("B1","B2","B3","B3_50","B4","B5","read_crps"):
            v=next(float(r["value"]) for r in gold if (r["model"],r["metric"],r["split"])==(ref,k,sp))
            np.testing.assert_allclose(curves[model][k][0],v,atol=2e-7,rtol=0)
    if check:return
    for model in ("M2","M4","M5","M245_M3","selected"):
        for k in ("B1","blind_crps"):np.testing.assert_allclose(curves[model][k],curves["bridge"][k],atol=1e-10)
        np.testing.assert_allclose(curves[model]["B2"]-curves["bridge"]["B2"],curves["bridge"]["read_crps"]-curves[model]["read_crps"],atol=1e-10)
    for model,ref in (("M5","bridge"),("M245","M24"),("M245_M3","M245"),("bridge_M3","bridge")):
        for k in ("read_crps","B4"):np.testing.assert_allclose(curves[model][k],curves[ref][k],atol=2e-7)
    for model,c in curves.items():
        if "read_crps" in c:c["CRPSS"]=1-c["read_crps"]/sup["Training marginal"]["crps"]
        if "B4" in c:c["BrierSkill"]=1-c["B4"]/sup["Training marginal"]["brier"]
        if "mean_square" in c:c["RMSE"]=np.sqrt(c["mean_square"])
    pts=[dict(split=sp,model=m,metric=k,**ep.summary(v)) for m,c in curves.items() for k,v in c.items()]
    pairs=[];primary=[]
    for model in ("bridge","M2","M4","M5","bridge_M3","M24","M245","M245_M3","selected"):
        for ref in ("anchor","parent","last","bridge","M2","M4","M5","linear2","linear4","linear5","M245","bridge_value","M245_value",*old.EXTERNAL):
            if ref==model:continue
            for k in curves[model].keys() & curves[ref].keys():
                if k in ("coverage90","width90","read_rate"):continue
                if k.startswith("B3") and ref in old.EXTERNAL and model!="M245_M3":continue
                dv=(curves[model][k]-curves[ref][k])*(1 if k in HIGH else -1)
                pairs.append(dict(split=sp,model=model,control=ref,metric=k,**ep.summary(dv)))
    family=[]
    for base in ("MTGP","NCDSSM-NL"):
        diff=curves[base]["read_crps"]-curves["M245_M3"]["read_crps"]
        pv=(1+np.sum(abs(diff[1:]-diff[0])>=abs(diff[0])))/len(diff);family.append((pv,base,diff))
    adj=0.
    for i,(pv,base,dv) in enumerate(sorted(family,key=lambda x:x[0])):
        adj=max(adj,min(1.,(2-i)*pv));primary.append(dict(split=sp,control=base,metric="read_crps",p=pv,holm=adj,**ep.summary(dv)))
    return pts,pairs,seeds,budgets,strata,primary,subsets

def main():
    torch.set_num_threads(1);train,val,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz");check="--check" in sys.argv
    splits=[calc(sp,train,val,extra,check) for sp in ("dev","outer")]
    if check:print("Reproduced 42 archived comparator cells and budget policies",flush=True);return
    OUT.mkdir(exist_ok=True,parents=True)
    for name,(a,z) in zip(("scores","paired","seeds","budgets","strata","primary","B1_strata"),zip(*splits)):write(name+".csv",a+z)
    audit=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]
    (OUT/"verification.json").write_text(json.dumps(dict(archived_cells=42,patient_draws=4000,seeds=audit),indent=2))
    from summarize import report
    report(OUT,NAMES)
if __name__=="__main__":main()
