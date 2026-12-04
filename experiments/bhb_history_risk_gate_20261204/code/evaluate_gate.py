"""Score the frozen classifier and all controls on paired development and reused outer patients."""
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.special import ndtr
from prepare_train import HERE,TMP,LARGE,key,get_features,weights,digest
from risk_gate import LOG_THRESHOLD,tail,predict,risk_probability

OPS=HERE.parent
OUT=Path("现在的研究工作/实验结果")/HERE.name
PREV=Path("tmp/bhb_equal_pool_holdout_20261204")
PRIOR_RESULTS=OUT.parent
SEEDS=(1204,4921,7351)
sys.path[:0]=[str(OPS/p) for p in ("bhb_large_pretrain_20261204","bhb_brier_pool_20261204")]
from score_round import score_dist
from infer_read import PostReportForecaster


def write(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_table(folder,name):
    with (PRIOR_RESULTS/folder/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def dev_cases():
    with gzip.open("tmp/bhb_five/cases_PRIVATE.pgz","rb") as f:
        train,dev,_,_=pickle.load(f)
    trp={r["pid"] for r in train}
    rows=[r for r in dev if r["task"]=="B" and r["arm"]=="read" and r["mode"]=="natural"]
    assert not trp.intersection(r["pid"] for r in rows)
    with gzip.open(LARGE/"inner_validation-B-keys_PRIVATE.gz","rb") as f:
        allkeys=pickle.load(f)
    ix=np.array([r["mode"]=="natural" for r in allkeys])
    keys=[r for r in allkeys if r["mode"]=="natural"]
    assert [key(r) for r in keys]==[key(r) for r in rows]
    ck=Path("tmp/bhb_five/NCDSSM-NL-B.pt")
    assert digest(ck)=="20d722709ab7172c5b8317dc81116cedecd5b562f22fa23894615eb49f72b76e"
    ref=PostReportForecaster(ck,.5).reference_moments(rows)
    laws=[]
    for seed in SEEDS:
        with np.load(f"tmp/bhb_sparse_readout_rerun_20261204/{seed}-B-reference_PRIVATE.npz") as f:
            laws.append(tuple(f["read_"+k][ix] for k in "wms"))
    return keys,np.array([r["y"] for r in rows]),get_features(rows),ref,laws


def outer_cases():
    spec=importlib.util.spec_from_file_location("outer_prepare",OPS/"bhb_equal_pool_holdout_20261204/prepare.py")
    previous=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    norm=json.loads((LARGE/"cohort.json").read_bytes())
    windows,records=previous.extract_outer(PREV/"outer_evaluation")
    keys,y,_,rows,tensors=previous.make_rows(windows,records,np.array(norm["norm_mu"]),np.array(norm["norm_sd"]))
    with gzip.open(PREV/"endpoints_PRIVATE.gz","rb") as f:
        archived,labels=pickle.load(f)
    assert keys==archived
    np.testing.assert_array_equal(y,labels)
    with np.load(PREV/"batch_PRIVATE.npz") as f:
        for k in tensors:
            np.testing.assert_array_equal(tensors[k],f[k])
    proof=json.loads((PREV/"prediction_audit.json").read_bytes())
    laws=[]
    for seed,prior in zip(SEEDS,proof["seeds"],strict=True):
        path=PREV/f"{seed}-read_PRIVATE.npz"
        assert seed==prior["seed"] and digest(path)==prior["output_sha256"]
        with np.load(path) as f:
            laws.append(tuple(f[k] for k in "wms"))
    return keys,np.asarray(y,float),get_features(rows),np.load(PREV/"ncd_read_PRIVATE.npy"),laws


def weighted_quantile(v,w,probs):
    ix=np.argsort(v)
    return np.interp(probs,np.cumsum(w[ix])-.5*w[ix],v[ix])


def evaluate(split,data,model):
    keys,y,x,ref,laws=data
    people,idx=np.unique([r["pid"] for r in keys],return_inverse=True)
    endpoints={};n=len(people)
    for r,v in zip(keys,y,strict=True):
        assert endpoints.setdefault((r["pid"],r["target"]),v)==v
    n_targets=len(endpoints);high=sum(int(v>=3) for v in endpoints.values())
    ybin=(y>=3).astype(float)
    w=weights(keys)
    np.testing.assert_allclose(np.bincount(idx,weights=w*n),np.ones(n))
    pmean=lambda vals: np.bincount(idx,weights=w*n*vals)
    pn=ndtr((ref[:,0]-LOG_THRESHOLD)/ref[:,1])
    methods=["dynamic","global_fit"]+[f"fixed_{i}" for i in (0,25,50,75,100)]
    seeds={m:[] for m in methods}
    per_seed=[];matched_errors=[];max_crps_difference=0.
    for seed,law in zip(SEEDS,laws,strict=True):
        preserved,p_dyn,a=predict(law,ref,x,model)
        assert preserved is law
        orig=score_dist(law,y)
        live=score_dist(preserved,y)
        np.testing.assert_array_equal(orig["crps"],live["crps"])
        max_crps_difference=max(max_crps_difference,float(abs(orig["crps"]-live["crps"]).max()))
        ps=tail(law)
        matched_errors.append((risk_probability(ps,pn,w@a)-ybin)**2)
        np.testing.assert_allclose(ps,orig["prob"],atol=1e-12,rtol=0)
        for method in methods:
            if method=="dynamic":
                use=a
            elif method=="global_fit":
                use=np.full(len(keys),model["constant_ncd_weight"])
            else:
                use=np.full(len(keys),int(method.split("_")[1])/100)
            prob=risk_probability(ps,pn,use)
            if method=="dynamic":
                np.testing.assert_array_equal(p_dyn,prob)
            assert np.all((prob>=0)&(prob<=1))
            err=(prob-ybin)**2
            vals=np.column_stack((err,live["crps"],abs(prob-ps),use))
            seeds[method].append(vals)
            per_seed.append(dict(split=split,method=method,seed=seed,brier=w@err,selective_crps=w@live["crps"]))
    draws=np.random.default_rng(20261204).integers(n,size=(4000,n))
    metrics=[];by_patient={};strata=[]
    for name,vals in seeds.items():
        score,crps,gap,weight=np.mean(vals,axis=0).T
        avg=pmean(score)
        by_patient[name]=avg
        lo,hi=np.quantile(avg[draws].mean(1),[.025,.975])
        q10,q50,q90=weighted_quantile(weight,w,[.1,.5,.9])
        metrics.append(dict(split=split,method=name,patients=n,windows=len(y),targets=n_targets,high_targets=high,
                            brier=avg.mean(),brier_ci_low=lo,brier_ci_high=hi,selective_crps=w@crps,
                            mean_ncd_weight=w@weight,ncd_weight_q10=q10,ncd_weight_q50=q50,ncd_weight_q90=q90,
                            mean_abs_risk_minus_selective_tail=w@gap))
        for flag in (0,1):
            mask=ybin==flag
            strata.append(dict(split=split,method=name,high=flag,distinct_targets=high if flag else n_targets-high,
                               brier=np.average(score[mask],weights=w[mask])))
    pairs=[]
    for name in methods[1:]:
        delta=by_patient[name]-by_patient["dynamic"]
        lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        pairs.append(dict(split=split,reference=name,control_minus_dynamic_brier=delta.mean(),ci_low=lo,ci_high=hi))
    diagnostic=[]
    def diagnostic_pair(candidate,control,candidate_errors,control_errors):
        diff=control_errors-candidate_errors
        lo,hi=np.quantile(diff[draws].mean(1),[.025,.975])
        diagnostic.append(dict(split=split,candidate=candidate,control=control,
                               candidate_brier=candidate_errors.mean(),control_brier=control_errors.mean(),
                               control_minus_candidate=diff.mean(),ci_low=lo,ci_high=hi))
    # Post-hoc descriptive contrasts. The matched constant uses features only and
    # is held at the observed cohort mean for the conditional paired interval.
    diagnostic_pair("dynamic","fixed_at_cohort_mean",by_patient["dynamic"],pmean(np.mean(matched_errors,axis=0)))
    for name in ("fixed_0","fixed_25","fixed_50","fixed_75"):
        diagnostic_pair(name,"fixed_100",by_patient[name],by_patient["fixed_100"])
    parent=("bhb_equal_pool_holdout_20261204","模型评分") if split=="outer_reused" else ("bhb_brier_pool_20261204","同人评分")
    prior={r["model"]:r for r in read_table(*parent) if r.get("history","natural")=="natural"}
    rows={r["method"]:r for r in metrics}
    checks=[abs(rows[m]["brier"]-float(prior[t]["brier"])) for m,t in
            (("fixed_0","selective"),("fixed_50","equal_pool"),("fixed_100","NCDSSM-NL"))]
    checks.append(abs(rows["dynamic"]["selective_crps"]-float(prior["selective"]["crps"])))
    assert max(checks)<2e-6,checks
    return metrics,pairs,per_seed,strata,diagnostic,dict(per_row_crps_change=max_crps_difference,archive_score_max_error=max(checks))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    model=json.loads((TMP/"frozen_gate.json").read_bytes())
    assert model["training"]["protocol_sha256"]==digest(HERE/"protocol.json")
    train_archive=read_table("bhb_brier_pool_20261204","训练折外诊断")
    with np.load(TMP/"train_PRIVATE.npz") as f:
        for name,var in (("selective","ps"),("NCDSSM-NL","pn")):
            ref=next(float(r["brier"]) for r in train_archive if r["model"]==name)
            actual=np.mean(((f[var]-f["y"])**2)@f["w"])
            np.testing.assert_allclose(actual,ref,atol=1e-12,rtol=0)
    dev,outer=dev_cases(),outer_cases()
    with gzip.open(LARGE/"train-P-keys_PRIVATE.gz","rb") as f:
        train_pids={r["pid"] for r in pickle.load(f)}
    dp,op=[{r["pid"] for r in data[0]} for data in (dev,outer)]
    assert len(dp)==25 and len(op)==30 and len(train_pids)==590
    assert dp.isdisjoint(op) and train_pids.isdisjoint(dp|op)
    results=[evaluate(name,data,model) for name,data in (("development",dev),("outer_reused",outer))]
    for j,name in enumerate(("风险评分","患者配对差","逐种子评分","高低血酮分层","补充配对诊断")):
        write(name,results[0][j]+results[1][j])
    audit=dict(frozen_gate_sha256=digest(TMP/"frozen_gate.json"),train_pretraining_patients=len(train_pids),
               overlap_train_dev=0,overlap_train_outer=0,overlap_dev_outer=0,
               development=results[0][-1],outer_reused=results[1][-1])
    (OUT/"复现核验.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    for r in results[1][0]:
        print(r["method"],r["brier"],r["mean_ncd_weight"],flush=True)

if __name__=="__main__":
    main()
