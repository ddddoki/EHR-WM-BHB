"""Replay the two frozen forecast tasks, the original prospective policy, and the binary module."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from risk_output import ReportRiskReadout

HERE=Path(__file__).resolve().parent
ARCH=HERE.parent/"bhb_sparse_readout_rerun_20261204"
BASE=HERE.parent/"bhb_sparse_routing5_20261204"
REV=HERE.parent/"bhb_sparse_readout_20261204"
sys.path[:0]=[str(BASE),str(REV)]
import train as base
from model import arms
from selective import SelectiveBHBForecaster
from readout import SparseBHBReadout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def run(net,head,data,task,reference):
    chunks=[]
    for start in range(0,len(data["x"]),48):
        ix=slice(start,start+48)
        b=base.take(data,ix)
        ref=None if task=="A" else tuple(reference["blind"][ix].T)
        raw,joint=net(b,task,ref)
        prior,post,_=arms(joint,b["panel"].double())
        out=dict(zip(("pi","xm","L","m","beta","sd"),joint)) if task=="B" else {}
        if task=="B":
            # Acquisition uses only the blind history, scheduled times and the raw prior.
            h,_,n=net.base.encode({k:b[k] for k in ("x","group","draw","q")})
            vf=base.extra_values(raw,b["q"],n)
            out["policy"]=net.base.value(torch.cat((h[:,0],vf),1)).squeeze(1)
            law,out["risk"]=head(post,torch.as_tensor(reference["read"][ix],device="cuda",dtype=torch.float64))
            assert law is post and ((out["risk"]>=0)&(out["risk"]<=1)).all()
        else:
            post=prior
        for name,dist in (("blind",prior),("read",post)):
            out.update({name+"_"+k:v for k,v in zip("wms",dist)})
        chunks.append({k:v.cpu().numpy() for k,v in out.items()})
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    norm=json.loads((base.OLD/"cohort.json").read_bytes())
    pinned=json.loads((ARCH/"pinned.json").read_bytes())
    for name in ("readout.py","selective.py"):
        assert sha(REV/name)==pinned["source"][name]
    head=ReportRiskReadout().cuda().eval()
    validation={}
    for seed in base.SEEDS:
        path=BASE/f"{seed}-main-final.pt"
        assert sha(path)==pinned["backbone"][str(seed)]
        b=base.Model("main").cuda()
        b.load_state_dict(base.load(path.stem))
        reader=SparseBHBReadout(norm["norm_mu"],norm["norm_sd"]).cuda().double()
        hw=ARCH/f"{seed}-readout.pt"
        assert sha(hw)==json.loads((ARCH/f"{seed}-complete.json").read_bytes())["readout"]["fit_hash"]
        reader.load_state_dict(torch.load(hw,map_location="cuda",weights_only=True))
        net=SelectiveBHBForecaster(b,reader).eval()
        for split in ("dev","outer"):
            with np.load(HERE/f"{split}-B-reference_PRIVATE.npz") as f:
                ref={k:f[k] for k in f.files}
            for task in "AB":
                if split=="dev":
                    full=base.dataset("inner_validation-"+task,-1)
                    data={k:full[k] for k in ("x","q","group","draw","panel")}
                else:
                    with np.load(HERE/f"outer-{task}-input_PRIVATE.npz") as f:data={k:torch.as_tensor(f[k],device="cuda") for k in f.files}
                vals=run(net,head,data,task,ref)
                if split=="dev":
                    suffix="updated" if task=="A" else "reference"
                    with np.load(ARCH/f"{seed}-{task}-{suffix}_PRIVATE.npz") as archive:
                        err=max(float(np.max(abs(vals[k]-archive[k]))) for k in vals if k not in ("policy","risk"))
                    assert err<1e-4,(seed,task,err)
                    validation[f"{seed}-{task}"]=err
                    if task=="B":
                        with np.load(BASE/f"{seed}-policy_PRIVATE.npz") as archive:
                            e=float(np.max(abs(vals["policy"]-archive["val_main"])))
                        assert e<1e-4,e
                        validation[f"{seed}-policy"]=e
                assert all(np.isfinite(v).all() for v in vals.values())
                np.savez_compressed(HERE/f"{seed}-{split}-{task}_PRIVATE.npz",**vals)
        print("replayed",seed,flush=True)
    (HERE/"gpu.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),archive_errors=validation,
           coefficients=[.25,.75],fitted_parameters=sum(v.numel() for v in head.parameters())),indent=2))
if __name__=="__main__":main()
