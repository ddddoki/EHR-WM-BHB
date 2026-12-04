"""Frozen five-benchmark replay using the original workspace and its private prediction caches."""
import csv
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPS = HERE.parent
if HERE.name == "code":
    OPS = Path("现在的研究工作/DKA血酮预测/研究文档/operations").resolve()
CFG = json.loads((HERE/"protocol.json").read_bytes())
MODEL = OPS/CFG["frozen_report_model"]
RESULTS = Path("现在的研究工作/实验结果")
OUT = RESULTS/CFG["experiment"]
sys.path.insert(0,str(OPS/"bhb_fixed_risk_five_20261204"))
import score_five_tasks as bench
sys.path.insert(0,str(MODEL))
from branch import crps, predict
from data import evaluation, law, t

NEW = "retained report branch"
OLD = "selective"
RISK = "archived fixed risk head"
METRICS = ("B1","B2","B3","B4","B5","read_crps")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(file,records):
    with (OUT/file).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def collect(store, split, metric, distributions, seeds):
    store[metric]=(dict(distributions),list(seeds))


def point_interval(curve):
    assert curve.shape==(4001,) and np.isfinite(curve).all()
    lo,hi=np.quantile(curve[1:],[.025,.975])
    return dict(score=curve[0],lo=lo,hi=hi)


def canonical(law, labels):
    weights,means,scales=(v.cpu().numpy() for v in law)
    return bench.sc.score_dist((weights/weights.sum(1,keepdims=True),means,scales),labels)


@torch.no_grad()
def apply_branch(split,task,keys,labels,mask,mat,coeff):
    selected=[key for key,keep in zip(keys,mask) if keep]
    y=t(labels[mask])
    if task=="A":
        scores=[]
        for seed in bench.SEEDS:
            with np.load(bench.TMP/f"{seed}-{split}-A_PRIVATE.npz") as z:
                prior=law(z,"blind",mask)
                out=predict(prior)
                assert all(torch.equal(a,b) for a,b in zip(prior,out))
                exact=canonical(out,labels[mask])["crps"]
                np.testing.assert_allclose(crps(out,y).cpu(),exact,atol=2e-6,rtol=2e-7)
                scores.append(exact)
        return {"B1":np.stack(scores)},[],[]
    matched,ycheck,blind,read,laws,maskcheck=evaluation(split)
    assert [bench.old.casekey(k) for k in matched]==[bench.old.casekey(k) for k in selected]
    np.testing.assert_array_equal(mask,maskcheck)
    torch.testing.assert_close(y,ycheck,atol=1e-6,rtol=1e-7)
    assert mat.shape[1]==len(y)
    scores={k:[] for k in ("B2","B4","read_crps")}
    decisions=[]
    for seed,(prior,old) in zip(bench.SEEDS,laws):
        revised=predict(prior,(old,blind,read),coeff)
        w,m,s=revised
        assert torch.isfinite(m).all() and (s>0).all() and (w>=0).all()
        torch.testing.assert_close(w.sum(1),torch.ones_like(y),atol=3e-7,rtol=0)
        p=((w/w.sum(1,keepdim=True))*torch.special.ndtr((m-math.log(3.))/s)).sum(1)
        assert ((p>=0)&(p<=1)).all()
        post_score=canonical(revised,labels[mask])
        prior_score=canonical(prior,labels[mask])
        e=post_score["crps"]
        np.testing.assert_allclose(crps(revised,y).cpu(),e,atol=2e-6,rtol=2e-7)
        np.testing.assert_allclose(p.cpu(),post_score["prob"],atol=1e-12,rtol=0)
        for key,values in (("B2",prior_score["crps"]-e),("read_crps",e),("B4",post_score["brier"])):
            scores[key].append(values)
        with np.load(bench.TMP/f"{seed}-{split}-B_PRIVATE.npz") as z:
            decisions.append(z["policy"][mask])
    return {k:np.stack(v) for k,v in scores.items()},decisions,selected


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    fit_path=RESULTS/CFG["frozen_report_model"]/"fit.json"
    assert digest(fit_path)==CFG["fit_sha256"] and digest(MODEL/"branch.py")==CFG["source_sha256"]
    coeff=t(json.loads(fit_path.read_bytes())["coefficients"])
    assert list(bench.SEEDS)==CFG["seeds"]
    extra=bench.read(bench.TMP/"outer-extra_PRIVATE.gz")
    prior_table={(r["split"],r["bench"],r["model"]):float(r["score"]) for r in
                 csv_rows(RESULTS/"bhb_fixed_risk_five_20261204/同人模型评分.csv")}
    prior_new={(r["split"],r["metric"]):float(r["point"]) for r in
               csv_rows(RESULTS/CFG["frozen_report_model"]/"scores.csv") if r["model"]=="candidate"}
    results=[];pairs=[];seeds=[];rates=[];errors=[];replay=[]
    for split in ("dev","outer"):
        outer=bench.outer_rows() if split=="outer" else None
        for task in "AB":
            snapshot={}
            with patch.object(bench,"summarize",partial(collect,snapshot)):
                bench.run(split,task,extra)
            for metric,(curves,_) in snapshot.items():
                for model,v in curves.items():
                    errors.append(abs(v[0]-prior_table[split,metric,model]))
            if split=="dev":
                keys,batch=bench.sc.cat("inner_validation",task)
                labels=batch["y"]
            else:
                keys=outer[task];labels=np.array([r["y"] for r in keys])
            mask=np.array([k["mode"]!="keep" if task=="A" else k["mode"]=="natural" for k in keys])
            mat=bench.weight_matrix([k for k,keep in zip(keys,mask) if keep])
            scores,policy,selected=apply_branch(split,task,keys,labels,mask,mat,coeff)
            if task=="B":
                fresh={}
                with patch.object(bench,"summarize",partial(collect,fresh)):
                    measured=bench.policy(split,selected,policy,scores["B2"],mat,extra)
                rates.extend(dict(row,rule=NEW if row["rule"]==bench.CAND else row["rule"]) for row in measured)
                # External selectors see the same new posterior. OLD retains its historical backend.
                controls,points=fresh["B3"]
                controls[OLD]=snapshot["B3"][0][bench.CAND]
                controls[NEW]=controls.pop(bench.CAND)
                snapshot["B3"]=(controls,points)
            for metric,(curves,seed_scores) in snapshot.items():
                if metric=="B3":
                    pass
                elif metric=="B5":
                    curves[NEW]=curves.pop(bench.CAND)
                    curves[OLD]=curves[NEW]
                else:
                    baseline=curves.pop(bench.CAND)
                    if metric=="B4":
                        curves[RISK]=baseline
                        curves[OLD]=curves.pop("original selective")
                    else:
                        curves[OLD]=baseline
                    vals=scores[metric]
                    curves[NEW]=mat@vals.mean(0)
                    seed_scores=vals@mat[0]
                    if metric=="B1":
                        np.testing.assert_allclose(curves[NEW],baseline,rtol=0,atol=1e-12)
                    if metric in ("B2","read_crps"):
                        replay.append(abs(curves[NEW][0]-prior_new[split,metric]))
                new=curves[NEW]
                for model,curve in curves.items():
                    results.append(dict(split=split,metric=metric,model=model,**point_interval(curve)))
                    if model!=NEW:
                        delta=(new-curve) if metric in ("B2","B3") else (curve-new)
                        pairs.append(dict(split=split,metric=metric,control=model,**point_interval(delta)))
                seeds.extend(dict(split=split,metric=metric,seed=seed,score=score)
                             for seed,score in zip(bench.SEEDS,seed_scores,strict=True))
            print("Completed",split,task,flush=True)
    assert max(errors)<3e-6 and max(replay)<3e-7,(max(errors),max(replay))
    assert len(seeds)==36
    save("scores.csv",results);save("paired.csv",pairs);save("seed_scores.csv",seeds)
    save("read_rates.csv",rates);save("cohorts.csv",bench.COUNTS)
    audit=dict(gpu=torch.cuda.get_device_name(),coefficients=coeff.tolist(),control_rows_replayed=len(errors),
               max_control_score_error=max(errors),max_previous_new_score_error=max(replay),
               fit_sha256=digest(fit_path),frozen_branch_sha256=digest(MODEL/"branch.py"),
               protocol_sha256=digest(HERE/"protocol.json"),bootstrap_replicates=4000)
    (OUT/"replay.json").write_text(json.dumps(audit,indent=2),"utf8")
    print(json.dumps(audit),flush=True)

if __name__=="__main__":
    main()
