"""Score all selectors with the archived common forecaster and patient bootstrap."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_fixed_three_prior_20261205"))
import score_fixed as prior

OUT=prior.OUT.parent/HERE.name
PRIVATE=prior.ROOT/"tmp"/HERE.name


def save_csv(name, rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def outer():
    rows,_,mask,_,W=prior.pe.case_data("outer","B")
    fixed=prior.saved(prior.TMP/"outer-fixed_PRIVATE.npz")
    extra=prior.b.read(prior.b.TMP/"outer-extra_PRIVATE.gz")
    refs=prior.selectors("outer",rows,extra,mask)
    gain=(fixed["blind"]-fixed["read"])[mask]
    scores={"M3":fixed["policy"][mask],"MTGP":refs["MTGP"],"EDDI":refs["EDDI"],"Random":np.zeros(len(rows))}
    assert W.shape==(4001,47) and len({r["pid"] for r in rows})==30
    return rows,W,gain,scores,fixed["original_selector"][mask]


def diagnose(rows,W,gain,scores,default):
    w=W[:1];m,g,d=[prior.allocation(s,w)[0] for s in (scores["M3"],scores["MTGP"],default)]
    m_only=(m-g).clip(0);g_only=(g-m).clip(0);shared=np.minimum(m,g)
    ids=np.array([r["pid"] for r in rows])
    gp=prior.b.old.gp_joint(prior.torch.load(prior.b.PRIV/"MTGP-B.pt",weights_only=True,map_location="cpu"))
    moments=[gp(r) for r in rows]
    gp_mean=np.array([np.exp(mu[3]+.5*cov[3,3]) for mu,cov in moments])
    gp_fraction=np.array([cov[3,:3]@np.linalg.solve(cov[:3,:3],cov[:3,3])/cov[3,3] for _,cov in moments])
    info={}
    for name,mass in (("both",shared),("m3_extra",m_only),("mtgp_extra",g_only)):
        idx=mass>1e-12
        info[name]=dict(mass=mass.sum(),windows=int(idx.sum()),patients=len(set(ids[idx])),
                        mean_gain=mass@gain/mass.sum(),contribution=mass@gain)
        for field,values in (("mean_report_to_target_hours",[r["t"]-r["c"] for r in rows]),
                             ("mean_history_arrivals",[len(r["seq"]) for r in rows]),
                             ("fraction_realized_gain_positive",gain>0),
                             ("mtgp_blind_mean_bhb",gp_mean),("mtgp_fraction_log_variance_removed",gp_fraction),
                             ("mtgp_predicted_report_value",scores["MTGP"])):
            info[name][field]=float(mass@np.asarray(values)/mass.sum())
    diff=prior.half(scores["M3"],W,gain)-prior.half(scores["MTGP"],W,gain)
    loo=[]
    for person in np.unique(ids):
        ww=w*(ids!=person);ww=ww/ww.sum()
        loo.append((prior.half(scores["M3"],ww,gain)-prior.half(scores["MTGP"],ww,gain)).item())
    contrib=np.array([((g-m)*gain)[ids==p].sum() for p in np.unique(ids)])
    info.update(default_changed_mass=np.abs(m-d).sum()/2,
                patients_reallocated=int(len(set(ids[np.abs(g-m)>1e-12]))),
                gap=float(diff[0]),gap_lower=float(np.quantile(diff[1:],.025)),
                gap_upper=float(np.quantile(diff[1:],.975)),
                loo_min=min(loo),loo_max=max(loo),loo_reverse=int(np.sum(np.array(loo)>0)),
                patients_favor_mtgp=int((contrib>1e-10).sum()),patients_favor_m3=int((contrib<-1e-10).sum()))
    # Post-hoc sensitivity: subtract only the explicit archived 40% short-gap
    # term. Keep the fitted residual and all other terms at their observed scores.
    base=prior.ROOT/"tmp"
    with np.load(base/"bhb_full_m1_m5_20261205/folds_PRIVATE.npz") as meta, np.load(base/"bhb_large_pretrain_20261204/train-B.npz") as tensors:
        q=tensors["q"][meta["B_mask"].astype(bool)].astype(float);wt=meta["B_weights"].astype(float)
    with np.load(prior.b.TMP/"outer-B-input_PRIVATE.npz") as tensors:
        fullq=tensors["q"].astype(float)
    outer_rows=prior.b.outer_rows()["B"]
    qtest=fullq[[r["mode"]=="natural" for r in outer_rows]]
    np.testing.assert_allclose(12*(qtest[:,0]-qtest[:,2]),[r["t"]-r["c"] for r in rows],atol=2e-6)
    gap=q[:,2]-q[:,0];gtest=qtest[:,2]-qtest[:,0]
    time_rank=((gtest[:,None]>gap)+.5*(gtest[:,None]==gap))@wt
    removed=scores["M3"]-.4*time_rank
    alt=prior.half(removed,W,gain)
    basecurve=prior.half(scores["M3"],W,gain)
    lo,hi=np.quantile((alt-basecurve)[1:],[.025,.975])
    info["posthoc_without_explicit_time_term"]=dict(score=alt[0],change=(alt-basecurve)[0],lower=lo,upper=hi,
                moved_mass=float(abs(prior.allocation(removed,w)[0]-m).sum()/2))
    print(json.dumps(info,indent=2),flush=True)
    (OUT/"selection_diagnosis.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows,W,gain,scores,default=outer()
    diagnose(rows,W,gain,scores,default)
    if "--diagnose" in sys.argv:return
    for name in ("OracleImitator","EIG-Cost"):
        with np.load(PRIVATE/f"{name}_PRIVATE.npz",allow_pickle=False) as z:
            assert list(map(tuple,z["keys"]))==[prior.b.old.casekey(r) for r in rows]
            scores[name]=z["score"]
    curves={k:prior.half(v,W,gain) for k,v in scores.items()}
    assert np.abs(curves["Random"]).max()<1e-12
    frozen=next(r for r in prior.rows(prior.OUT/"five_benches.csv") if r["split"]=="outer" and r["bench"]=="B3")
    for method,key in (("M3","fixed"),("MTGP","MTGP"),("EDDI","EDDI")):
        np.testing.assert_allclose(curves[method][0],float(frozen[key]),atol=1e-10)
    records=[]
    for a,av in curves.items():
        for b,bv in curves.items():
            delta=av-bv;lo,hi=np.quantile(delta[1:],[.025,.975])
            records.append(dict(method=a,comparator=b,score=av[0],difference=delta[0],lower=lo,upper=hi))
    save_csv("outer_b3_paired.csv",records)
    for r in records:
        if r["comparator"]=="M3" or r["comparator"]=="Random":print(r)


if __name__=="__main__":main()
