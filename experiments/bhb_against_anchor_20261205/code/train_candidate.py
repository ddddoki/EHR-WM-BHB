"""Fit the candidate on training data and compare its frozen outputs with the exact anchor."""
import json
import os
from pathlib import Path
import time
import numpy as np
import torch

import diagnose
from diagnose import old
from heads_anchor import Evidence,expanded,pair_exchange,fit_brier
import marginal

HERE=Path(__file__).resolve().parent
p=old.p
SEED=p.seed
os.umask(0o077)


def larger_parent(d):
    raw=p.base.arr("train-B")
    mask=~raw["keep"].bool()
    base=p.at(p.prior.make_train_joint(SEED,raw),mask)
    a=p.base.take(raw,mask);ins=p.inputs(a)
    assert torch.equal(a["person"],d["person"]) and torch.equal(a["fold"],d["fold"])
    y=d["y"];x=d["panel"]
    source=tuple(torch.empty_like(v) for v in base)
    count=[]
    for f in range(3):
        keep=(d["fold"]!=f)&d["natural"];held=d["fold"]==f
        assert set(d["person"][keep].tolist()).isdisjoint(d["person"][held].tolist())
        count.append(len(d["person"][keep].unique()))
        model=p.fit_joint(p.at(base,keep),p.at(ins,keep),y[keep],x[keep],d["natw"][keep],"main")
        with torch.no_grad():
            for buf,v in zip(source,model(p.at(base,held),*p.at(ins,held))):buf[held]=v
    return dict(d,source=source,features=old.prev.features(a,source)),count


def fit_evidence(d):
    h=Evidence().cuda()
    src=expanded(d["source"]);w=d["natw"]/d["natw"].sum()
    opt=torch.optim.Adam(h.parameters(),lr=.03)
    for it in range(2 if p.smoke else 100):
        opt.zero_grad()
        j=h(src,d["features"]["fresh"])
        law=old.condition(j,d["panel"])[0]
        loss=w@p.crps(law,d["y"])/3.104+.025*h.theta.square().sum()
        loss.backward()
        assert h.theta.grad.isfinite().all()
        if it==0:assert h.theta.grad.norm()>1e-12
        opt.step()
    return h.eval()


def anchor(d,calibration):
    return old.transfer_panel(expanded(d["source"]),d,calibration)


def run():
    start=time.monotonic()
    old_data,_=old.prepare()
    d,counts=larger_parent(old_data)
    # Sensitivity only: the old objective and box are held fixed.
    # The historical gate-matching check belongs solely to the original replay.
    old_check=diagnose.audit(d,check_saved=False)
    m1,m1audit=marginal.fit(p)
    manifest=json.loads((HERE/"anchor.json").read_bytes())
    spec=next(a for a in manifest["checkpoints"] if a["seed"]==SEED)
    for which in ("parent","panel"):
        assert old.digest(p.ROOT/spec[which+"_file"])==spec[which+"_sha256"]
    cal=torch.load(p.ROOT/spec["panel_file"],weights_only=True,map_location="cuda")["report"]["calibration"]
    nat=d["natural"];fold=d["fold"][nat]
    x0=d["y"][nat].new_empty(len(fold));x1=torch.empty_like(x0)
    for f in range(3):
        train=old.subset(d,nat&(d["fold"]!=f));held=old.subset(d,nat&(d["fold"]==f))
        assert set(train["person"].tolist()).isdisjoint(held["person"].tolist())
        h=fit_evidence(train)
        with torch.no_grad():
            j=h(expanded(held["source"]),held["features"]["fresh"])
            for v,frac in ((x0,0.),(x1,1.)):
                v[fold==f]=old.risk(old.condition(pair_exchange(j,frac),held["panel"])[0])
    t=old.subset(d,nat)
    frac,brieraudit=fit_brier(x0,x1,(t["y"]>=3).double(),t["natw"],t["person"],SEED)
    m2=fit_evidence(t)
    # No M3 training and no M5 optimizer.
    case=old.subset(d,torch.arange(len(nat),device=nat.device)<12)
    j=expanded(case["source"]);az=anchor(case,cal)
    def updated(joint,ctx):return pair_exchange(m2(joint,ctx),frac)
    def verify(pre,post,panel):
        a=old.condition(pre,panel)[0];b=old.condition(post,panel)[0]
        for v,z in zip(a,b):torch.testing.assert_close(v,z,rtol=2e-7,atol=2e-7)
        return max(float((v-z).abs().max()) for v,z in zip(a,b))
    verify(updated(j,case["features"]["fresh"]),updated(az,case["features"]["fresh"]),case["panel"])
    if p.smoke:
        print("A and B GPU fits, gate and frozen M5 checks passed",flush=True);return
    ck=HERE/f"{SEED}-candidate.pt"
    torch.save(dict(marginal_weights=m1,evidence=m2.state_dict(),brier_fraction=frac,
                    anchor_parent=spec["parent_sha256"],anchor_m5=spec["panel_sha256"]),ck)
    err=0.
    with torch.no_grad():
        for sp in ("dev","outer"):
            def batch(k):
                return p.base.arr("inner_validation-"+k) if sp=="dev" else p.bundle(p.FIX/f"outer-{k}-input_PRIVATE.npz")
            aa=batch("A");bb=batch("B")
            z=p.bundle(p.HERE/f"{SEED}-main-{sp}_PRIVATE.npz");a=p.bundle(p.HERE/f"{SEED}-mainA-{sp}_PRIVATE.npz")
            alaw=tuple(a[k] for k in "wms")
            sparse=p.history(aa)[:,1];newa=marginal.set_archived_weights(alaw,(1-sparse)*m1[0]+sparse*m1[1])
            src=tuple(z[k] for k in p.tag);features=old.prev.features(bb,src)
            data=dict(source=src,features=features,geom=old.geometry(src))
            prior=old.prev.before(src);base=expanded(src);az=anchor(data,cal)
            law2=m2(az,features["fresh"]);before2=m2(base,features["fresh"])
            for level,j,raw in ((1,az,base),(2,law2,before2),(3,pair_exchange(law2,.5),pair_exchange(before2,.5)),
                                (4,pair_exchange(law2,frac),pair_exchange(before2,frac))):
                panel=bb["panel"].double();err=max(err,verify(raw,j,panel))
                # Check both the BHB and panel branch marginals, including the coupling change.
                orig=base[0];k=orig.shape[1]
                if j[0].shape[1]==2*k:
                    home,moved=j[0].split(k,1)
                    for masses in (home+moved,home+moved.flip(1)):torch.testing.assert_close(masses,orig)
                sd=(j[4].square().sum(2)+j[5].square()).sqrt()
                for part in sd.split(k,1):torch.testing.assert_close(part,prior[2],rtol=2e-7,atol=2e-7)
                out=old.archived.encode_joint(j,prior,panel)
                out.update({"A_"+k:v for k,v in zip("wms",newa)})
                out.update(policy=z["policy"],train_policy=z["train_policy"])
                np.savez_compressed(HERE/f"{SEED}-{sp}-{level}_PRIVATE.npz",**{k:v.cpu().numpy() for k,v in out.items()})
    audit=dict(seed=SEED,seconds=time.monotonic()-start,checkpoint_sha256=old.digest(ck),
               frozen_M5=spec["panel_sha256"],frozen_parent=spec["parent_sha256"],max_M5_error=err,
               M1=m1audit,M2=m2.theta.tolist(),M4=dict(fraction=float(frac),**brieraudit),
               M2_M4_training_patients=len(t["person"].unique()),M2_M4_training_windows=len(t["y"]),
               bigger_parent_fit_people=counts,old_gate_larger_proxy=old_check,
               old_gate_diagnostic=json.loads((HERE/f"{SEED}-diagnostic.json").read_bytes()))
    (HERE/f"{SEED}-done.json").write_text(json.dumps(audit,indent=2))
    print("completed",SEED,round(audit["seconds"],1),flush=True)


if __name__=="__main__":run()
