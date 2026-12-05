"""Paired outer-patient error audit. Only aggregate counts and means leave the private folder."""
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("prior_eval",HERE.parent/"bhb_against_anchor_20261205"/"evaluate.py")
ev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
b=ev.b
TMP=Path("tmp")/HERE.name
OUT=ev.pe.ep.ROOT/HERE.name

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def run():
    rows,dt,mask,y,W=ev.pe.case_data("outer","B")
    weights=W[0]; event=(y>=3).astype(float)
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    mt=extra["MTGP","B"]["read_crps"][mask]
    gb=extra["GRU-D","B"]["B4"][mask]
    gprob=np.where(event,1-np.sqrt(gb),np.sqrt(gb))
    people,idx=np.unique([r["pid"] for r in rows],return_inverse=True)
    assert len(people)==30 and len({r["target"] for r in rows})==31
    hist=ev.read_table(ev.pe.ep.ROOT/"bhb_against_anchor_20261205"/"scores.csv")
    for name,key,v in (("MTGP","read_crps",mt),("GRU-D","B4",gb)):
        gold=next(float(r["value"]) for r in hist if (r["model"],r["metric"],r["split"])==(name,key,"outer"))
        np.testing.assert_allclose(weights@v,gold,atol=1e-10)
    fields=dict(target_y=y,event=event,MTGP_CRPS=mt,GRUD_Brier=gb,GRUD_risk=gprob)
    for name in ("anchor","candidate"):
        if name=="candidate" and not (TMP/"1204-outer-4_PRIVATE.npz").exists():continue
        result=[]
        for seed in b.SEEDS:
            z=ev.load("anchor",seed,"outer") if name=="anchor" else ev.saved(TMP/f"{seed}-outer-4_PRIVATE.npz")
            result.append(b.old.dist({k:z[k][mask] for k in ("read_w","read_m","read_s")},"read",y))
        cr,br,med,pr=[np.mean([r[k] for r in result],axis=0) for k in ("crps","brier","median","prob")]
        if name=="anchor":
            for key,v in (("read_crps",cr),("B4",br)):
                gold=next(float(r["value"]) for r in hist if (r["model"],r["metric"],r["split"])==(name,key,"outer"))
                np.testing.assert_allclose(weights@v,gold,atol=1e-10)
        fields.update({name+"_"+k:v for k,v in dict(CRPS=cr,Brier=br,median=med,risk=pr,median_error=med-y,
            CRPS_gap=cr-mt,Brier_gap=br-gb).items()})
    detail=[]
    for i in range(len(people)):
        ix=idx==i;wt=weights[ix]/weights[ix].sum()
        detail.append(dict(alias=f"P{i+1:02}",window_targets=int(ix.sum()),windows=len({r["win"] for r,ok in zip(rows,ix) if ok}),targets=len({r["target"] for r,ok in zip(rows,ix) if ok}),
                           **{k:float(wt@v[ix]) for k,v in fields.items()}))
    for k in fields:np.testing.assert_allclose(np.mean([r[k] for r in detail]),weights@fields[k],atol=1e-12)
    def group(r):
        return ("both" if r["anchor_Brier_gap"]>0 else "CRPS_only") if r["anchor_CRPS_gap"]>0 else ("Brier_only" if r["anchor_Brier_gap"]>0 else "neither")
    for r in detail:
        r["anchor_loss_pattern"]=group(r)
        if "candidate_CRPS_gap" in r:
            for k in ("CRPS","Brier"):
                r[k+"_gap_reduction"]=r["anchor_"+k+"_gap"]-r["candidate_"+k+"_gap"]
    write(TMP/"outer_patient_errors_PRIVATE.csv",detail)
    def profile(label,rr):
        row=dict(stratum=label,patients=len(rr),**{k:np.mean([r[k] for r in rr]) if rr else "" for k in fields if k.endswith(("_gap","median_error")) or k in ("event","GRUD_risk","anchor_risk","candidate_risk")})
        if "candidate_CRPS_gap" in detail[0]:
            for k in ("CRPS","Brier"):
                row[k+"_improved"]=sum(r[k+"_gap_reduction"]>1e-12 for r in rr)
                row[k+"_losses_after"]=sum(r["candidate_"+k+"_gap"]>0 for r in rr)
                row[k+"_new_wins"]=sum(r["anchor_"+k+"_gap"]>0>=r["candidate_"+k+"_gap"] for r in rr)
            row["both_improved"]=sum(min(r["CRPS_gap_reduction"],r["Brier_gap_reduction"])>1e-12 for r in rr)
        return row
    groups=[profile(g,[r for r in detail if group(r)==g]) for g in ("both","CRPS_only","Brier_only","neither")]
    groups.extend(profile(label,[r for r in detail if func(r)]) for label,func in (
        ("all",lambda r:True),("event",lambda r:r["event"]==1),("non_event",lambda r:r["event"]==0),
        ("mixed_event",lambda r:0<r["event"]<1),
        ("CRPS_loss_high_median",lambda r:r["anchor_CRPS_gap"]>0 and r["anchor_median_error"]>0),
        ("CRPS_loss_low_median",lambda r:r["anchor_CRPS_gap"]>0 and r["anchor_median_error"]<=0),
        ("Brier_loss_event",lambda r:r["anchor_Brier_gap"]>0 and r["event"]==1),
        ("Brier_loss_non_event",lambda r:r["anchor_Brier_gap"]>0 and r["event"]==0)))
    write(OUT/"error_groups.csv",groups)
    print(json.dumps(groups))
    for g in ("both","CRPS_only","Brier_only"):
        print(g,[r["alias"] for r in detail if group(r)==g])
if __name__=="__main__":run()
