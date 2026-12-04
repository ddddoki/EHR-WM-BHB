"""Run the archived B forecast interface on the assigned CUDA GPU."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROUTER = HERE.parent/"bhb_sparse_routing5_20261204"
REV = HERE.parent/"bhb_sparse_readout_20261204"
ARCH = HERE.parent/"bhb_sparse_readout_rerun_20261204"
sys.path[:0] = [str(ROUTER),str(REV)]
import train as base
from model import arms
from readout import SparseBHBReadout
from selective import SelectiveBHBForecaster


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def distribution(net,batch,reference):
    chunks = []
    for start in range(0,len(reference),48):
        ix = slice(start,start+48)
        part = base.take(batch,ix)
        _,joint = net(part,"B",(reference[ix,0],reference[ix,1]))
        _,read,_ = arms(joint,part["panel"].double())
        chunks.append([v.cpu().numpy() for v in read])
    return {k:np.concatenate(values) for k,values in zip("wms",zip(*chunks))}


def main():
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    expected = json.loads((ARCH/"pinned.json").read_bytes())
    for name in ("selective.py","readout.py"):
        assert digest(REV/name) == expected["source"][name]
    info = json.loads((base.OLD/"cohort.json").read_bytes())
    manifest = json.loads((HERE/"input_audit.json").read_bytes())
    assert digest(HERE/"batch_PRIVATE.npz")==manifest["batch_sha256"]
    with np.load(HERE/"batch_PRIVATE.npz") as f:
        assert set(f.files)=={"x","q","group","draw","panel","ref_blind"}
        data = {k:torch.as_tensor(f[k],device="cuda") for k in f.files if k!="ref_blind"}
        outer_ref = f["ref_blind"].copy()
    dev = base.dataset("inner_validation-B",-1)
    with np.load(ARCH/"blind_moments_PRIVATE.npz") as f:
        dev_ref = f["moments"]
    proof = []
    for seed in base.SEEDS:
        weight = ROUTER/f"{seed}-main-final.pt"
        head_path = ARCH/f"{seed}-readout.pt"
        assert digest(weight)==expected["backbone"][str(seed)]
        backbone = base.Model("main").cuda()
        backbone.load_state_dict(base.load(weight.stem))
        head = SparseBHBReadout(info["norm_mu"],info["norm_sd"]).double().cuda()
        head.load_state_dict(torch.load(head_path,map_location="cuda",weights_only=True))
        net = SelectiveBHBForecaster(backbone,head).eval()
        control = distribution(net,dev,dev_ref)
        with np.load(ARCH/f"{seed}-B-reference_PRIVATE.npz") as archived:
            error = max(float(np.max(abs(v-archived["read_"+k]))) for k,v in control.items())
        assert error < 1e-4,error
        read = distribution(net,data,outer_ref)
        assert all(np.isfinite(v).all() for v in read.values())
        file = HERE/f"{seed}-read_PRIVATE.npz"
        np.savez_compressed(file,**read)
        proof.append(dict(seed=seed,backbone_sha256=digest(weight),head_sha256=digest(head_path),
                          development_max_abs_error=error,output_sha256=digest(file)))
    audit = dict(seeds=proof,gpu=torch.cuda.get_device_name(),batch_sha256=manifest["batch_sha256"])
    (HERE/"prediction_audit.json").write_text(json.dumps(audit,indent=2))
    print("All three archived seed forecasts replayed; outer inference complete.",flush=True)

if __name__=="__main__":
    main()
