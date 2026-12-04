"""Private training-only runner in the shared research directory layout."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from read_head import OrthogonalReportHead

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LONG = ROOT / "bhb_full_m1_m5_20261205"
sys.path[:0] = [str(LONG), str(ROOT / "bhb_report_risk_20261204")]
import train_anchored as prior
from model import arms
from modules import JointHead, history, score_energy, score_risk
from network import crps

prior.HERE = ROOT / "bhb_brier_pool_20261204"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sobol_grid(seed, pairs):
    grid = torch.quasirandom.SobolEngine(10, scramble=True, seed=seed).draw(pairs, dtype=torch.float64)
    grid = grid.cuda().clamp(1e-10, 1 - 1e-10)
    for start in (1, 6):
        grid[:, start:start + 4] = torch.special.ndtri(grid[:, start:start + 4])
    return grid


def run(seed, smoke):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.set_device(0)
    with np.load(LONG / "folds_PRIVATE.npz") as meta:
        take = torch.tensor(meta["B_mask"], dtype=torch.bool, device="cuda")
        weights = torch.tensor(meta["B_weights"], dtype=torch.float64, device="cuda")
    raw = prior.base.arr("train-B")
    assert torch.equal(take, raw["natural"].bool()) and take.sum().item() == 147
    assert torch.unique(raw["person"][take]).numel() == 102
    torch.testing.assert_close(weights.sum(), weights.new_tensor(1.))
    with torch.no_grad():
        joint = tuple(v[take] for v in prior.make_train_joint(seed, raw))
        data = {k: v[take] for k, v in raw.items()}
        if smoke:
            joint = tuple(v[:8] for v in joint)
            data = {k: v[:8] for k, v in data.items()}
            weights = weights[:8] / weights[:8].sum()
        sd = json.loads((prior.base.OLD / "cohort.json").read_bytes())["norm_sd"]
        anchor = LONG / f"{seed}-heads.pt"
        older = JointHead(sd, timed=True).cuda()
        older.load_state_dict(torch.load(anchor, map_location="cuda", weights_only=True)["long"])
        q = data["q"].double()
        joint = older(joint, q)
        sparse = history(data)[:, 1]
        panel, y = data["panel"].double(), data["y"].double()
        blind, initial_read, _ = arms(joint, panel)
    head = OrthogonalReportHead(sd[2], sd[3]).cuda()
    for expected, actual in zip(joint, head(joint, q, sparse)):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    with torch.no_grad():
        head.theta[0] = 0.4
        perturbed = head(joint, q, sparse)
        new_blind, new_read, _ = arms(perturbed, panel)
        for a, b in zip(blind, new_blind):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        assert (new_read[1] - initial_read[1]).abs().max().item() > 1e-7
        axis = head.direction(joint[2])
        assert axis[:, 2].abs().max().item() < 1e-10
        assert ((joint[2].transpose(1, 2) @ head.difference) * axis).sum(1).abs().max().item() < 1e-10
        head.theta.zero_()
    grids = [sobol_grid(seed + i, 128 if smoke else 4096) for i in range(4)]
    opt = torch.optim.Adam(head.parameters(), lr=0.022)
    steps = 2 if smoke else 180
    for step in range(steps):
        opt.zero_grad()
        jp = head(joint, q, sparse)
        _, post, panel_nll = arms(jp, panel)
        score = crps(post, y) / 3.104 + 0.45 * score_risk(post, y) + 0.10 * panel_nll
        score = score + 0.40 * score_energy(jp, panel, y, grids[step % 4], sd[1])
        loss = weights @ score + 0.04 * head.theta.square().sum()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(head.theta.grad).all()
        if step == 0:
            assert head.theta.grad.norm().item() > 1e-9
            print(f"CUDA first gradient verified, seed={seed}, smoke={smoke}", flush=True)
        opt.step()
    torch.cuda.synchronize()
    if smoke:
        print(f"Smoke passed in {time.monotonic()-start:.1f}s", flush=True)
        return
    for a, b in zip(blind, arms(head(joint, q, sparse), panel)[0]):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    ckpt = HERE / f"{seed}-direction.pt"
    tmp = ckpt.with_suffix(".part")
    torch.save({"seed": seed, "additional_head": head.cpu().state_dict(), "long_sha256": sha(anchor)}, tmp)
    tmp.replace(ckpt)
    report = dict(seed=seed, patients=102, targets=104, windows=147, steps=steps,
                  coefficients=head.theta.detach().tolist(), seconds=time.monotonic()-start,
                  gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  checkpoint_sha256=sha(ckpt), protocol_sha256=sha(HERE/"protocol.json"),
                  independent_validation_started=False)
    out = HERE / f"{seed}-fit.json"
    out.with_suffix(".part").write_text(json.dumps(report, indent=2, allow_nan=False))
    out.with_suffix(".part").replace(out)
    print(f"Fit frozen, seed={seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=(1204, 4921, 7351))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    run(args.seed, args.smoke)
