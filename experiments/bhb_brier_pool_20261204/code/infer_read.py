"""Deployable adapter for the frozen NCDSSM on the report-read arm of the case builder."""
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_sparse_readout_20261204'))
from reference_adapter import FrozenBlindReference
from risk_pool import BrierPool,exceedance

class PostReportForecaster:
    def __init__(self,ncd_checkpoint,pool_weight,device='cuda'):
        self.reference=FrozenBlindReference(ncd_checkpoint,device=device)
        self.pool=BrierPool(pool_weight)
    def reference_moments(self,rows):
        for r in rows:
            if (r.get('arm')!='read' or r.get('task')!='B' or not r['seq'] or
                    r['seq'][-1][0]!=r['c'] or not r['c']<r['t']):
                raise ValueError('Expected report-read B inputs with panel received before prediction target')
        if not rows:return np.empty((0,2))
        clean=[{k:r[k] for k in ('seq','c','t')} for r in rows]
        ref=self.reference
        return ref.evaluate(ref.model,clean,ref.mean,ref.sd,ref.device)
    def __call__(self,read_distribution,rows):
        moments=self.reference_moments(rows)
        t=torch.as_tensor(moments,device=read_distribution[0].device,dtype=read_distribution[0].dtype)
        dist=self.pool.read_distribution(read_distribution,t[:,0],t[:,1])
        return dist,exceedance(dist)
