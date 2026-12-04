"""Rebuild all frozen modules and verify the normal inference route on full development batches."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from anchored_readout import AnchoredReportReadout
from report_forecaster import ReportForecaster

HERE=Path(__file__).resolve().parent
FROZEN=HERE.parent/'bhb_sparse_readout_rerun_20261204'
sys.path.insert(0,str(HERE.parent/'bhb_sparse_readout_20261204'))
from selective import SelectiveBHBForecaster
from readout import SparseBHBReadout
sys.path.insert(0,str(HERE.parent/'bhb_sparse_routing5_20261204'))
import train as base
from model import arms

@torch.no_grad()
def main(seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    norm=json.loads((base.OLD/'cohort.json').read_text())
    backbone=base.Model('main').cuda()
    backbone.load_state_dict(base.load(f'{seed}-main-final'))
    a=SparseBHBReadout(norm['norm_mu'],norm['norm_sd']).double().cuda()
    a.load_state_dict(torch.load(FROZEN/f'{seed}-readout.pt',weights_only=True))
    b=AnchoredReportReadout(norm['norm_sd']).cuda()
    b.load_state_dict(torch.load(HERE/f'{seed}-anchored.pt',weights_only=True))
    net=ReportForecaster(SelectiveBHBForecaster(backbone,a),b).eval()
    errors={}
    with np.load(FROZEN/'blind_moments_PRIVATE.npz') as r:ref=r['moments']
    for task in ('A','B'):
        d=base.dataset('inner_validation-'+task,-1)
        filename=FROZEN/f'{seed}-A-updated_PRIVATE.npz' if task=='A' else HERE/f'{seed}-anchored_PRIVATE.npz'
        worst=0.
        with np.load(filename) as target:
            for i in range(0,len(d['q']),48):
                ix=slice(i,i+48)
                batch=base.take(d,ix)
                # Report values enter only the subsequent condition operation.
                forecast_inputs={k:batch[k] for k in ('x','q','group','draw')}
                _,joint=net(forecast_inputs,task,None if task=='A' else (ref[ix,0],ref[ix,1]))
                blind,read,_=arms(joint,batch['panel'].double())
                for name,v in [('blind',blind),('read',read if task=='B' else blind)]:
                    for k,u in zip('wms',v):
                        worst=max(worst,float(abs(u.cpu().numpy()-target[name+'_'+k][ix]).max()))
        assert worst<1e-5,(task,worst)
        errors[task]=dict(rows=len(d['q']),max_error=worst)
    (HERE/f'{seed}-live.json').write_text(json.dumps(errors))
    print('live interface verified',seed,errors)
if __name__=='__main__':main(int(sys.argv[1]))
