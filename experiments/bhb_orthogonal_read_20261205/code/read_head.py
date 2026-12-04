"""One additional electrolyte direction in the archived conditional Gaussian mixture."""
import torch
from torch import nn


class OrthogonalReportHead(nn.Module):
    def __init__(self, sodium_sd, chloride_sd):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.register_buffer("difference", torch.tensor([sodium_sd, -chloride_sd, 0.], dtype=torch.float64))
        self.register_buffer("common", torch.tensor([sodium_sd, chloride_sd, 0.], dtype=torch.float64))

    def direction(self, chol):
        transpose = chol.transpose(1, 2)
        difference = transpose @ self.difference
        bicarbonate = torch.zeros_like(difference)
        bicarbonate[:, 2] = 1
        axis = torch.linalg.cross(difference, bicarbonate, dim=-1)
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sign = (axis * (transpose @ self.common)).sum(-1, keepdim=True).sign()
        return axis * sign

    def forward(self, joint, query, sparse_history):
        weight, centers, chol, bhb_mean, loading, residual_sd = joint
        gap_hours = (query[:, 0] - query[:, 1]).clamp_min(0) * 12
        features = torch.stack((torch.ones_like(gap_hours), (-gap_hours / 4).exp(), sparse_history.double()), dim=1)
        correction = 0.65 * torch.tanh(features @ self.theta)
        ratio = loading / residual_sd[:, None] + correction[:, None] * self.direction(chol)
        total_sd = (residual_sd.square() + loading.square().sum(1)).sqrt()
        new_sd = total_sd / (1 + ratio.square().sum(1)).sqrt()
        return weight, centers, chol, bhb_mean, ratio * new_sd[:, None], new_sd
