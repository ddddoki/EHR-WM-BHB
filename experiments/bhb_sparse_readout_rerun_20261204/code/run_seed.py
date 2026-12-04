"""Run one fixed-protocol seed on the GPU assigned by the launcher."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REVISION = HERE.parent/'bhb_sparse_readout_20261204'
sys.path.insert(0, str(REVISION))
import fit_readout as fit
import export_oof
import verify_interface
from selective import SelectiveBHBForecaster
from model import arms
base = fit.previous

def write(name, data):
    (HERE/name).write_text(json.dumps(data, indent=2), encoding='utf8')

@torch.no_grad()
def export_b_oof(seed):
    folds = base.arr('train-B')['fold'].cpu().numpy()
    merged = {}
    used = np.zeros(len(folds), dtype=bool)
    max_error = 0.
    for k in range(3):
        net = base.Model('main').cuda().eval()
        net.load_state_dict(base.load(f'{seed}-main-{k}'))
        file = HERE/f'{seed}-fold{k}-replay_PRIVATE.npz'
        base.export(net,base.dataset('train-B', k, 'test'),'B',file)
        mask = folds == k
        with np.load(file) as new, np.load(fit.PREV/f'{seed}-main-{k}-oof_PRIVATE.npz') as old:
            assert not used[mask].any()
            for key in (f'{arm}_{v}' for arm in ('blind','read') for v in 'wms'):
                vals = new[key]
                assert mask.sum()==len(vals) and np.isfinite(vals).all()
                max_error = max(max_error, float(abs(vals-old[key]).max()))
                if key not in merged:
                    merged[key]=np.empty((len(mask),vals.shape[1]),dtype=vals.dtype)
                merged[key][mask]=vals
        used[mask]=True
    assert used.all() and max_error<1e-4, max_error
    np.savez_compressed(HERE/f'{seed}-B-oof_PRIVATE.npz', **merged)
    return max_error

@torch.no_grad()
def predict(seed, head):
    prior = base.Model('main').cuda()
    prior.load_state_dict(base.load(f'{seed}-main-final'))
    net = SelectiveBHBForecaster(prior, head).eval()
    data = base.dataset('inner_validation-B', -1)
    manifest = json.loads((HERE/'reference.json').read_text())
    assert manifest['input_sha256']==hashlib.sha256((base.OLD/'inner_validation-B.npz').read_bytes()).hexdigest()
    with np.load(HERE/'blind_moments_PRIVATE.npz') as source:
        ref = source['moments']
    assert ref.shape==(len(data['x']),2)
    chunks = []
    error = 0.
    for i in range(0,len(ref),48):
        ix = slice(i,i+48)
        batch = base.take(data,ix)
        raw,p = net(batch,'B',(ref[ix,0],ref[ix,1]))
        raw = tuple(v.double() for v in raw)
        a,e,_ = arms(p,batch['panel'].double())
        _,orig,_ = arms(raw,batch['panel'].double())
        for left,right in ((raw[0],p[0]),(raw[1],p[1]),(raw[2],p[2]),(orig[0],e[0])):
            assert torch.equal(left,right)
        w,m,s = a
        w = w/w.sum(1,keepdim=True)
        mu = (w*m).sum(1)
        sd = (w*(s.square()+(m-mu[:,None]).square())).sum(1).sqrt()
        error = max(error,float(abs(torch.stack((mu,sd),1).cpu().numpy()-ref[ix]).max()))
        out = dict(zip(('pi','xm','L','m','beta','sd'),p))
        for tag, arm in [('blind',a),('read',e)]:
            out.update({tag+'_'+key:v for key,v in zip('wms',arm)})
        chunks.append({k:v.cpu().numpy() for k,v in out.items()})
    assert error<1e-6
    np.savez_compressed(HERE/f'{seed}-B-reference_PRIVATE.npz',**{k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]})
    return dict(log_moment_max_error=error,panel_parameter_error=0.,route_weight_error=0.)

def main(seed):
    assert seed in base.SEEDS
    fit.HERE = export_oof.HERE = verify_interface.HERE = HERE
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    start = time.time()
    print('started',seed,os.environ['CUDA_VISIBLE_DEVICES'], flush=True)
    pinned=json.loads((HERE/'pinned.json').read_text())
    for name,signature in pinned['source'].items():
        assert hashlib.sha256((REVISION/name).read_bytes()).hexdigest()==signature,name
    assert hashlib.sha256((fit.PREV/f'{seed}-main-final.pt').read_bytes()).hexdigest()==pinned['backbone'][str(seed)]
    export_oof.export(seed,'A')
    replay_error=export_b_oof(seed)
    torch.cuda.synchronize()
    replay_peak = torch.cuda.max_memory_allocated()/2**20
    head, meta=fit.fit(seed)
    fit.evaluate(seed,head,meta)
    reference=predict(seed,head)
    audit=verify_interface.check(seed,fit.INFO)
    torch.cuda.synchronize()
    gpu=torch.cuda.get_device_properties(0)
    write(f'{seed}-complete.json',dict(seed=seed, start_unix=start, end_unix=time.time(),gpu_name=gpu.name,
          gpu_index=int(os.environ['ASSIGNED_INDEX']),total_mib=gpu.total_memory/2**20,
          peak_active_mib=max(replay_peak,torch.cuda.max_memory_allocated()/2**20),
          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
          oof_B_max_error=replay_error,readout=meta,reference=reference,interface=audit))
    print('complete',seed,flush=True)

if __name__=='__main__':
    main(int(sys.argv[1]))
