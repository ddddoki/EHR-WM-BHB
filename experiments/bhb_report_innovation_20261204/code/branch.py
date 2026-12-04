"""Read-only electrolyte update on the frozen selective blood-ketone prior."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
EXPERIMENT = "bhb_report_innovation_20261204"
previous = HERE.parent / "bhb_large_pretrain_20261204"
if HERE.name == "code":
    previous = HERE.parents[1] / "bhb_large_pretrain_20261204" / "code"
sys.path.insert(0, str(previous))
from network import crps


def log_moments(law):
    w, m, s = law
    w = w / w.sum(1, keepdim=True)
    mean = (w * m).sum(1, keepdim=True)
    return mean, (w * (s.square() + (m - mean).square())).sum(1, keepdim=True).sqrt()


def transport(law, source, dest):
    w, m, s = law
    ratio = dest[:, 1:] / source[:, 1:]
    return w, dest[:, :1] + (m - source[:, :1]) * ratio, s * ratio


def design(ref_blind, ref_read):
    change = ((ref_read[:, 0] - ref_blind[:, 0]) / ref_blind[:, 1]).abs()
    g = change / (1 + change)
    return torch.stack((1 - g, g), dim=1)


def mix(first, second, fraction):
    f = fraction[:, None]
    return (torch.cat(((1-f)*first[0], f*second[0]), 1),
            torch.cat((first[1], second[1]), 1), torch.cat((first[2], second[2]), 1))


def predict(prior, report=None, coefficients=None):
    if report is None:
        return prior
    old_read, ref_blind, ref_read = report
    alpha = design(ref_blind, ref_read) @ coefficients
    update = transport(prior, ref_blind, ref_read)
    return mix(old_read, update, alpha)
