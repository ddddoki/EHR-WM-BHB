"""Offline ACTMED selection rule for one whole electrolyte report per window."""

import argparse
import ast
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch


UPSTREAM_COMMIT = "e16a7b59b1fd17f1615f3f51343eeb209cf45fc8"
HIGH_BHB = 3.0
SAMPLES = 1024
SOBOL_SEED = 1204
RIDGE = 0.10
COVARIANCE_SHRINKAGE = 0.05


def load_author_kl(repo):
    source = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{UPSTREAM_COMMIT}:lib/bed.py"]
    ).decode("utf-8")
    module = ast.parse(source)
    bed_model = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "BEDModel")
    method = next(node for node in bed_model.body if isinstance(node, ast.FunctionDef)
                  and node.name == "calculate_kl_divergence")
    # Load the pinned calculator without importing the Azure backend in lib/model.py.
    isolated = ast.Module(body=[method], type_ignores=[])
    namespace = {"np": np}
    exec(compile(isolated, f"{repo}/lib/bed.py", "exec"), namespace)
    return namespace[method.name]


class LocalSurrogate:
    """Regularized joint model for electrolytes and log BHB, conditional on visible history."""

    def __init__(self, x, panel, bhb, weight):
        if (bhb <= 0).any() or not torch.isfinite(panel).all() or not torch.isfinite(bhb).all():
            raise ValueError("Training labels must be finite and BHB must be positive")
        if weight.shape != bhb.shape or not (torch.isfinite(weight) & (weight > 0)).all():
            raise ValueError("Training weights must be finite, positive, and aligned to BHB")
        weight = weight / weight.sum()
        visible = torch.isfinite(x)
        counts = (weight[:, None] * visible).sum(0).clamp_min(1e-12)
        clean = torch.where(visible, x, 0)
        self.center = (weight[:, None] * clean).sum(0) / counts
        centered = torch.where(visible, x - self.center, 0)
        self.scale = ((weight[:, None] * centered.square()).sum(0) / counts).sqrt().clamp_min(1e-6)
        self.has_missing = visible.any(0) & ~visible.all(0)
        features = self.features(x)

        target = torch.cat((panel, bhb.log()[:, None]), dim=1)
        self.output_center = (weight[:, None] * target).sum(0)
        target = target - self.output_center
        self.output_scale = (weight[:, None] * target.square()).sum(0).sqrt().clamp_min(1e-6)
        target = target / self.output_scale
        gram = features.T @ (weight[:, None] * features)
        penalty = RIDGE * torch.eye(features.shape[1], dtype=x.dtype, device=x.device)
        penalty[0, 0] = 0
        self.coef = torch.linalg.solve(gram + penalty, features.T @ (weight[:, None] * target))
        residual = target - features @ self.coef
        covariance = residual.T @ (weight[:, None] * residual)
        diagonal = torch.diag(covariance.diag().clamp_min(1e-6))
        covariance = (1 - COVARIANCE_SHRINKAGE) * covariance + COVARIANCE_SHRINKAGE * diagonal
        panel_covariance = covariance[:3, :3]
        self.panel_cholesky = torch.linalg.cholesky(panel_covariance)
        self.response = torch.linalg.solve(panel_covariance, covariance[:3, 3])
        self.prior_sd = covariance[3, 3].clamp_min(1e-8).sqrt()
        self.posterior_sd = (covariance[3, 3] - covariance[3, :3] @ self.response).clamp_min(1e-8).sqrt()

    def features(self, x):
        visible = torch.isfinite(x)
        standardized = torch.where(visible, (x - self.center) / self.scale, 0)
        missing = (~visible[:, self.has_missing]).to(dtype=x.dtype)
        return torch.cat((torch.ones_like(x[:, :1]), standardized, missing), dim=1)

    def probabilities(self, x):
        target_location = self.features(x) @ self.coef
        # At unit reading cost, rank by the author's expected Bernoulli KL.
        # The same draw carries all three electrolytes and preserves their correlations.
        uniform = torch.quasirandom.SobolEngine(3, scramble=True, seed=SOBOL_SEED).draw_base2(
            int(math.log2(SAMPLES)), dtype=x.dtype
        ).to(x.device)
        standard_normal = torch.special.ndtri(uniform.clamp(1e-9, 1 - 1e-9))
        panel_residual = standard_normal @ self.panel_cholesky.T
        panel_draws = target_location[:, None, :3] + panel_residual
        posterior_location = target_location[:, 3, None] + (panel_draws - target_location[:, None, :3]) @ self.response
        threshold = (math.log(HIGH_BHB) - self.output_center[3]) / self.output_scale[3]
        prior = torch.special.ndtr((target_location[:, 3] - threshold) / self.prior_sd)
        posterior = torch.special.ndtr((posterior_location - threshold) / self.posterior_sd)
        return prior.cpu().numpy(), posterior.cpu().numpy()


def run(input_path, output_path, vendor, device):
    calculate_kl = load_author_kl(vendor)
    with np.load(input_path, allow_pickle=False) as raw:
        x_train = np.asarray(raw["x_train"], dtype=np.float64)
        panel_train = np.asarray(raw["panel_train"], dtype=np.float64)
        bhb_train = np.asarray(raw["y_train"], dtype=np.float64).reshape(-1)
        patient = np.asarray(raw["group_train"]).reshape(-1)
        clusters, inverse, sizes = np.unique(patient, return_inverse=True, return_counts=True)
        weight = raw["train_weight"] if "train_weight" in raw else 1 / sizes[inverse]
        weight = np.asarray(weight, dtype=np.float64).reshape(-1)
        if x_train.ndim != 2 or panel_train.shape != (len(x_train), 3) or len(bhb_train) != len(x_train):
            raise ValueError("Training features, panels and labels must align by row")
        if len(patient) != len(x_train):
            raise ValueError("Training group codes must align with training rows")
        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float64, device=device)
        with torch.no_grad():
            surrogate = LocalSurrogate(tensor(x_train), tensor(panel_train), tensor(bhb_train), tensor(weight))
            scores = {}
            for split in ("outer", "dev"):
                key = f"x_{split}"
                if key not in raw:
                    continue
                prior, posterior = surrogate.probabilities(tensor(raw[key]))
                score = np.asarray([
                    calculate_kl(None, prior_value, posterior_draws)
                    for prior_value, posterior_draws in zip(prior, posterior)
                ])
                if not (np.isfinite(score).all() and (score >= -1e-10).all()):
                    raise ValueError("Non-finite or negative expected information gain")
                scores[f"{split}_score"] = score
    if "outer_score" not in scores:
        raise ValueError("No outer features supplied")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **scores)
    print(json.dumps({
        "method": "ACTMED, local probabilistic surrogate",
        "upstream_commit": UPSTREAM_COMMIT,
        "train_rows": len(x_train),
        "train_patients": len(clusters),
        "device": str(device),
        "panel_draws": SAMPLES,
        "selector_outcome": "BHB >= 3 mmol/L",
        "rows_scored": {key: len(value) for key, value in scores.items()},
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, default=Path("tmp/bhb_recent_b3_20261207/vendor/actmed"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.input, args.output, args.vendor, torch.device(args.device))
