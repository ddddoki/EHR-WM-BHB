"""Replay each task-specific comparator with its original checkpoint on the outer cases."""
import sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_sparse_routing5_20261204"))
import train as base
from model import qf

@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    for seed in base.SEEDS:
        for model,task in (("s1","A"),("s2","B"),("s3","B"),("s4","B"),("s5","B")):
            net=base.Model(model).cuda().eval()
            net.load_state_dict(base.load(f"{seed}-{model}-final" if model=="s3" else f"{seed}-{model}--1"))
            with np.load(HERE/f"outer-{task}-input_PRIVATE.npz") as f:
                b={k:torch.as_tensor(f[k],device="cuda") for k in f.files}
            path=HERE/f"{seed}-{model}-outer_PRIVATE.npz"
            if model=="s3":
                val=net.head(torch.cat((net.encode(b)[0][:,0],qf(b["q"])),1)).squeeze(1)
                np.savez_compressed(path,policy=val.cpu().numpy())
            else:
                base.export(net,b,task,path)
    print("Completed outer task-specific controls.",flush=True)
if __name__=="__main__":main()
