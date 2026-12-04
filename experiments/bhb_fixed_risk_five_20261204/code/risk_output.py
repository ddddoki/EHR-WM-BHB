"""Fixed post-report classification readout for high BHB."""
import math
import torch
from torch import nn


class ReportRiskReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("ncd_weight",torch.tensor(.75,dtype=torch.float64))

    def forward(self,selective_read,ncd_read):
        weights,means,scales=selective_read
        if ncd_read.shape!=(len(weights),2) or not (ncd_read.isfinite().all() and (ncd_read[:,1]>0).all()):
            raise ValueError("Expected one post-report NCDSSM-NL mean and positive SD per row")
        if not (weights.shape==means.shape==scales.shape and (scales>0).all()):
            raise ValueError("Invalid selective mixture")
        log_threshold=math.log(3.)
        p_selective=((weights/weights.sum(1,keepdim=True))*torch.special.ndtr((means-log_threshold)/scales)).sum(1)
        p_ncd=torch.special.ndtr((ncd_read[:,0]-log_threshold)/ncd_read[:,1])
        probability=torch.lerp(p_selective,p_ncd,self.ncd_weight.to(p_selective))
        return selective_read,probability
