"""Generate blind and report-read NCDSSM predictions on each held-out training patient."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'bhb_report_risk_20261204'
CASE=HERE.parent/'bhb_five_20261204'
BACK=HERE.parent/'bhb_sparse_routing5_20261204'

def inputs(rows):
    return [{k:r[k] for k in ('seq','c','t')} for r in rows]

def main(fold):
    os.environ['BHB_STAGED']='1'
    sys.path[:0]=[str(PREV/'ncd_runtime'),str(CASE)]
    import ncd_only
    spec=importlib.util.spec_from_file_location('pool_reference_train',CASE/'train.py')
    baseline=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.NCD=ncd_only.NCD
    def make(kind):
        assert kind=='NCDSSM-NL'
        return ncd_only.NCD()
    baseline.make=make
    torch.set_num_threads(1)
    start=time.time()
    with gzip.open(CASE/'cases_PRIVATE.pgz','rb') as f:
        training=pickle.load(f)[0]
    training=[r for r in training if r['task']=='B']
    with gzip.open(PREV/'train-B-keys_PRIVATE.gz','rb') as f:keys=pickle.load(f)
    with np.load(BACK/'train-B-meta_PRIVATE.npz') as meta:folds=meta['fold']
    ids=np.flatnonzero(folds==fold)
    held={keys[i]['pid'] for i in ids}
    fit_rows=[r for r in training if r['pid'] not in held]
    assert held.isdisjoint({r['pid'] for r in fit_rows})
    def key(r):return tuple(r[k] for k in ('pid','win','target','mode'))
    index={(key(r),r['arm']):r for r in training}
    blind=[index[key(keys[i]),'blind'] for i in ids]
    read=[index[key(keys[i]),'read'] for i in ids]
    assert all(b['seq']==r['seq'][:-1] and r['seq'][-1][0]==r['c'] and r['c']<r['t'] for b,r in zip(blind,read))
    mu,sd=baseline.fold_scales(fit_rows,'B')
    net=baseline.fit('NCDSSM-NL','B',fit_rows,mu,sd,'cuda','Brier-OOF-'+str(fold))
    torch.save(dict(state=net.state_dict(),mu=mu.tolist(),sd=sd.tolist()),HERE/f'ncd-fold{fold}.pt')
    a=baseline.evaluate(net,inputs(blind),mu,sd,'cuda')
    b=baseline.evaluate(net,inputs(read),mu,sd,'cuda')
    assert np.isfinite(a).all() and np.isfinite(b).all() and (a[:,1]>0).all() and (b[:,1]>0).all()
    with np.load(PREV/f'ncd-fold{fold}_PRIVATE.npz') as old:
        np.testing.assert_array_equal(old['rows'],ids)
        replay=float(np.abs(a-old['moments']).max())
    np.savez_compressed(HERE/f'ncd-fold{fold}_PRIVATE.npz',rows=ids,moments=a,read_moments=b)
    (HERE/f'{fold}-crossfit.json').write_text(json.dumps(dict(fold=fold,fit_patients=len({r['pid'] for r in fit_rows}),
        excluded_patients=len(held),excluded_views=len(ids),seconds=time.time()-start,blind_replay_max_error=replay)))
    print('completed',fold,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
