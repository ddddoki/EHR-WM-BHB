"""Refit the original NCDSSM protocol, excluding each D4 fold's patients from all training rows."""
import gzip
import importlib.util
import json
import os
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
CASE=HERE.parent/'bhb_five_20261204'
OLD=HERE.parent/'bhb_large_pretrain_20261204'
BACK=HERE.parent/'bhb_sparse_routing5_20261204'

def main(fold):
    os.environ['BHB_STAGED']='1'
    sys.path[:0]=[str(HERE/'ncd_runtime'),str(CASE)]
    import ncd_only
    spec=importlib.util.spec_from_file_location('ncd_baseline',CASE/'train.py')
    tr=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    tr.NCD=ncd_only.NCD
    def make(kind):
        assert kind=='NCDSSM-NL'
        return ncd_only.NCD()
    tr.make=make
    torch.set_num_threads(1)
    with gzip.open(CASE/'cases_PRIVATE.pgz','rb') as f:dataset=pickle.load(f)
    rows=[r for r in dataset[0] if r['task']=='B']
    with gzip.open(HERE/'train-B-keys_PRIVATE.gz','rb') as f:keys=pickle.load(f)
    with np.load(BACK/'train-B-meta_PRIVATE.npz') as meta:folds=meta['fold']
    held={r['pid'] for r,k in zip(keys,folds) if k==fold}
    fitting=[r for r in rows if r['pid'] not in held]
    assert len(held)==sum(1 for pid in {r['pid'] for r in keys} if pid in held)
    assert held.isdisjoint({r['pid'] for r in fitting})
    def key(r):return tuple(r[v] for v in ('pid','win','target','mode'))
    blind={key(r):r for r in rows if r['arm']=='blind'}
    heldrows=[blind[key(r)] for r,k in zip(keys,folds) if k==fold]
    clean=lambda rr:[{field:r[field] for field in ('seq','c','t')} for r in rr]
    mu,sd=tr.fold_scales(fitting,'B')
    assert (sd>0).all() and np.isfinite(mu).all()
    # Sanity check the extracted runtime against the archived production NCDSSM.
    net=make('NCDSSM-NL').cuda().eval()
    saved=torch.load(HERE/'ncd_runtime/frozen-NCD.pt',weights_only=True)
    net.load_state_dict(saved['state'])
    val=next(r for r in dataset[1] if r['task']=='B' and r['arm']=='blind')
    check=tr.evaluate(net,clean([val]),np.array(saved['mu']),np.array(saved['sd']),'cuda')
    assert (check[:,1]>0).all() and np.isfinite(check).all()
    begin=time.time()
    net=tr.fit('NCDSSM-NL','B',fitting,mu,sd,'cuda','report-crossfit-'+str(fold))
    pred=tr.evaluate(net,clean(heldrows),mu,sd,'cuda')
    assert pred.shape==(len(heldrows),2) and (pred[:,1]>0).all() and np.isfinite(pred).all()
    np.savez_compressed(HERE/f'ncd-fold{fold}_PRIVATE.npz',rows=np.flatnonzero(folds==fold),moments=pred)
    audit=dict(fold=fold,fit_patients=len({r['pid'] for r in fitting}),held_patients=len(held),train_views=len(fitting),
               held_rows=len(heldrows),seconds=time.time()-begin,check_mean_sd=check[0].tolist())
    # Keep the numeric spot-check pair private.
    (HERE/f'ncd-fold{fold}_PRIVATE.json').write_text(json.dumps(audit))
    print('reference fold complete',fold,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
