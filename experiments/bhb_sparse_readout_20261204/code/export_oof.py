"""Export only patient-out-of-fold forecasts needed to learn a new BHB readout."""
from pathlib import Path
import os,sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;PREV=HERE.parent/'bhb_sparse_routing5_20261204'
sys.path.insert(0,str(PREV))
import train as previous
@torch.no_grad()
def export(seed,task):
    source=previous.arr('train-'+task);fold=source['fold'].cpu().numpy()
    merged={};filled=np.zeros(len(fold),bool)
    for k in range(3):
        mask=fold==k
        if task=='B':
            with np.load(PREV/f'{seed}-main-{k}-oof_PRIVATE.npz') as f:
                vals={key:f[key] for key in f.files if key.startswith(('blind_','read_'))}
        else:
            net=previous.Model('main').cuda()
            net.load_state_dict(previous.load(f'{seed}-main-{k}'))
            net.eval();d=previous.dataset('train-A',k,'test');chunks=[]
            for i in range(0,len(d['x']),64):
                batch=previous.take(d,slice(i,i+64));tokens,meta,n=net.encode(batch)
                p=net.joint(tokens[:,0],meta,n,batch['q'])
                prior=previous.arms(p,batch['panel'])[0]
                chunks.append([z.cpu().numpy() for z in prior])
            vals={'blind_'+tag:np.concatenate([z[j] for z in chunks]) for j,tag in enumerate('wms')}
            vals.update({'read_'+tag:vals['blind_'+tag] for tag in 'wms'})
        assert not filled[mask].any()
        for key,value in vals.items():
            if key not in merged:merged[key]=np.empty((len(fold),value.shape[1]),dtype=value.dtype)
            assert len(value)==mask.sum() and np.isfinite(value).all()
            merged[key][mask]=value
        filled[mask]=True
    assert filled.all()
    np.savez_compressed(HERE/f'{seed}-{task}-oof_PRIVATE.npz',**merged)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    for seed in previous.SEEDS:
        for task in 'AB':export(seed,task)
    print('Exported patient-exclusive A and B forecasts for 3 independent seeds.',flush=True)

