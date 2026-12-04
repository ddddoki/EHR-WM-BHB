"""Drop-in wrapper for the locked selective forecaster with a learned B-task joint update."""
import torch
from torch import nn

class ReportForecaster(nn.Module):
    def __init__(self,selective,report_update):
        super().__init__()
        self.selective=selective.eval().requires_grad_(False)
        self.report_update=report_update.eval()

    @torch.no_grad()
    def forward(self,batch,task,reference=None):
        raw,forecast=self.selective(batch,task,reference)
        if task=='B':
            forecast=self.report_update(forecast,batch['q'])
        return raw,forecast
