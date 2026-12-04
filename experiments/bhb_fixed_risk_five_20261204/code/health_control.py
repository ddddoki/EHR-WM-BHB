"""Replay the paper-based HealthArc baseline from its frozen backbone and trained adapters."""
import gzip
import json
import os
from pathlib import Path
import pickle
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"bhb_five_20261204"


def prepare():
    from prepare_inputs import TMP,outer_rows
    rows=outer_rows()
    def clean(r):return {k:r[k] for k in ("seq","t","c")}
    cases={k:[clean(r) for r in rr] for k,rr in rows.items()}
    cases["read"]=[clean(dict(r,seq=r["seq"]+((r["c"],(None,None,*r["px"])),))) for r in rows["B"]]
    with gzip.open(TMP/"health-inputs_PRIVATE.gz","wb") as f:pickle.dump(cases,f)


def predict():
    os.environ.update(BHB_STAGED="1",BHB_QWEN=str(BASE/"qwen"),TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0,str(BASE))
    from train import make,evaluate
    with gzip.open(HERE/"health-inputs_PRIVATE.gz","rb") as f:cases=pickle.load(f)
    with gzip.open(BASE/"cases_PRIVATE.pgz","rb") as f:_,dev,_,_=pickle.load(f)
    out={}
    for task in "AB":
        net=make("HealthArc").cuda().eval()
        ck=torch.load(BASE/f"HealthArc-{task}.pt",map_location="cpu",weights_only=True)
        assert set(ck["state"])=={k for k,v in net.named_parameters() if v.requires_grad}
        assert not net.load_state_dict(ck["state"],strict=False).unexpected_keys
        mu,sd=map(np.array,(ck["mu"],ck["sd"]))
        for k in ([task] if task=="A" else [task,"read"]):
            out[k]=evaluate(net,cases[k],mu,sd,"cuda")[:,0]
        del net
    np.savez_compressed(HERE/"health-means_PRIVATE.npz",**out)
    print("completed HealthArc",flush=True)
if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else predict()
