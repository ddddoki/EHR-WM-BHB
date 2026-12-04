"""Replay both published comparators and evaluate the locked report-head fit."""
import csv
import hashlib
import json

import numpy as np
import torch

from branch import HERE, crps, design, log_moments, predict
from data import LARGE, OUT, ROUTER, SEEDS, counts, evaluation, law, rows, t, weights


def write_csv(name, records):
    with (OUT/name).open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def array(x):
    return x.detach().cpu().numpy()


def matrix(keys):
    unique, idx=np.unique([r["pid"] for r in keys],return_inverse=True)
    n=len(unique)
    draws=np.random.default_rng(20261204).integers(n,size=(4000,n))
    freq=np.vstack([np.ones(n),[np.bincount(row,minlength=n) for row in draws]])
    m=freq[:,idx]*weights(keys)[None,:]
    np.testing.assert_allclose(m.sum(1),1.)
    return m


def summarize(values):
    lo,hi=np.quantile(values[1:],[.025,.975])
    return dict(point=values[0],lo=lo,hi=hi)


def scores(prior,post,y):
    b=crps(prior,y)
    r=crps(post,y)
    return torch.stack((b,b-r,r))


def gaussian(ref):
    return torch.ones_like(ref[:,:1]),ref[:,:1],ref[:,1:]


def diagnose(seed,mask,p,r,y):
    with np.load(ROUTER/f"{seed}-main--1-B_PRIVATE.npz") as z:
        raw0,raw1=law(z,"blind",mask),law(z,"read",mask)
    b0,s0=log_moments(raw0)
    r0,_=log_moments(raw1)
    b1,s1=log_moments(p)
    r1,_=log_moments(r)
    standardized=((r0-b0)/s0-(r1-b1)/s1).abs().max().item()
    weight_error=(r[0]-raw1[0]).abs().max().item()
    assert standardized<3e-4 and weight_error<3e-4,(standardized,weight_error)
    vals=dict(original_blind_crps=crps(raw0,y),original_read_crps=crps(raw1,y),
              original_abs_log_mean_update=(r0-b0).abs().flatten(),
              selective_abs_log_mean_update=(r1-b1).abs().flatten(),
              original_absolute_standardized_update=((r0-b0)/s0).abs().flatten(),
              selective_absolute_standardized_update=((r1-b1)/s1).abs().flatten())
    return {k:array(v) for k,v in vals.items()},standardized,weight_error


def main():
    torch.set_num_threads(1)
    fit=json.loads((OUT/"fit.json").read_text("utf8"))
    assert fit["protocol_sha256"]==hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest()
    coeff=t(fit["coefficients"])
    train_ids={r["pid"] for r in rows(LARGE/"train-B-keys_PRIVATE.gz")}
    score_rows=[];pair_rows=[];seed_rows=[];cohorts=[];diagnostics={}
    previous=OUT.parent/"bhb_fixed_risk_five_20261204/同人模型评分.csv"
    with previous.open(encoding="utf-8-sig") as stream:
        archived={(r["split"],r["bench"],r["model"]):float(r["score"]) for r in csv.DictReader(stream)}
    for split in ("dev","outer"):
        keys,y,blind,read,laws,mask=evaluation(split)
        ids={r["pid"] for r in keys}
        assert train_ids.isdisjoint(ids)
        train_ids.update(ids)
        mat=matrix(keys)
        per={"selective":[],"candidate":[],"NCDSSM-NL":[]}
        debug=[]
        for seed,(p,r) in zip(SEEDS,laws):
            prior=predict(p)
            assert all(torch.equal(u,v) for u,v in zip(p,prior))
            post=predict(p,(r,blind,read),coeff)
            torch.testing.assert_close(post[0].sum(1),torch.ones_like(y),atol=3e-7,rtol=0)
            assert (post[0]>=0).all() and (post[2]>0).all()
            per["selective"].append(array(scores(p,r,y)))
            per["candidate"].append(array(scores(prior,post,y)))
            if split=="dev":
                debug.append(diagnose(seed,mask,p,r,y))
        per["NCDSSM-NL"].append(array(scores(gaussian(blind),gaussian(read),y)))
        a=array(design(blind,read)@coeff)
        cohorts.append(dict(split=split,**counts(keys),mean_weight=mat[0]@a,min_weight=a.min(),max_weight=a.max()))
        curves={}
        for model,by_seed in per.items():
            metrics=np.stack(by_seed)
            assert np.isfinite(metrics).all()
            for j,metric in enumerate(("blind_crps","B2","read_crps")):
                v=mat@metrics[:,j,:].mean(0)
                curves[model,metric]=v
                score_rows.append(dict(split=split,model=model,metric=metric,**summarize(v)))
                for seed,score in zip(SEEDS if len(metrics)>1 else ["shared"],metrics[:,j,:]@mat[0]):
                    seed_rows.append(dict(split=split,model=model,seed=seed,metric=metric,score=score))
                if model!="candidate" and metric!="blind_crps":
                    tag="selective + risk readout" if model=="selective" else model
                    np.testing.assert_allclose(v[0],archived[split,metric,tag],atol=3e-7,rtol=0)
        np.testing.assert_array_equal(curves["candidate","blind_crps"],curves["selective","blind_crps"])
        for other in ("selective","NCDSSM-NL"):
            for metric in ("B2","read_crps"):
                direction=1 if metric=="B2" else -1
                d=direction*(curves["candidate",metric]-curves[other,metric])
                pair_rows.append(dict(split=split,control=other,metric=metric,**summarize(d)))
        if split=="dev":
            diagnostics={k:float(mat[0]@np.mean([res[0][k] for res in debug],0)) for k in debug[0][0]}
            diagnostics.update(max_standardized_shift_difference=max(r[1] for r in debug),
                               max_posterior_weight_difference=max(r[2] for r in debug))
    for file,records in (("scores.csv",score_rows),("paired.csv",pair_rows),
                         ("cohorts.csv",cohorts),("seeds.csv",seed_rows)):
        write_csv(file,records)
    (OUT/"diagnosis.json").write_text(json.dumps(diagnostics,indent=2),"utf8")
    print("Verified both archived comparators on both cohorts; blind distributions identical.")

if __name__=="__main__":
    main()
