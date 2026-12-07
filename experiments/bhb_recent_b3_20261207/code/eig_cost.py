"""Fit the group-level EIG-Cost BHB selector using the author algorithm on CUDA.

Algorithm and architecture reference:
https://github.com/JosephBingham/EIG_Cost/tree/da1d0ce86832a764ab7a5479f278839b9fd26f12
The three electrolytes form the one candidate action. The scorer exports its
continuous pre-stop utility so the common B3 evaluation can allocate its budget.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (1204, 4921, 7351)
RISK_BINS = (1.0, 3.0)
N_CLASSES = len(RISK_BINS) + 1
PANEL_WIDTH = 3
LATENT_WIDTH = 48
CLASSIFIER_EPOCHS = 50
CVAE_EPOCHS = 30
BATCH_SIZE = 32
MC_SAMPLES = 300
ACTION_COST = 1.0
COST_LAMBDA = 0.005
LEARNING_RATE = 5e-4


class MaskAwareClassifier(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        layers = []
        n_inputs = 2 * n_features
        for width, dropout in ((256, 0.3), (128, 0.3), (64, 0.2)):
            layers.extend(
                (nn.Linear(n_inputs, width), nn.ReLU(), nn.BatchNorm1d(width, eps=1e-3, momentum=0.01), nn.Dropout(dropout))
            )
            n_inputs = width
        self.network = nn.Sequential(*layers, nn.Linear(n_inputs, N_CLASSES))

    def forward(self, values, mask):
        return self.network(torch.cat((values * mask, mask), dim=-1))


class ConditionalPanelVAE(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2 * n_features, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.location = nn.Linear(64, LATENT_WIDTH)
        self.log_variance = nn.Linear(64, LATENT_WIDTH)
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_WIDTH + n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, PANEL_WIDTH),
        )

    def encode(self, values, mask):
        summary = self.encoder(torch.cat((values * mask, mask), dim=-1))
        return self.location(summary), self.log_variance(summary)

    def decode(self, latent, mask):
        return self.decoder(torch.cat((latent, mask), dim=-1))


def init_dense(layer):
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


def scale_from_train(matrix):
    is_visible = np.isfinite(matrix)
    matrix = np.where(is_visible, matrix, 0.0)
    n = np.maximum(is_visible.sum(axis=0), 1)
    mu = matrix.sum(axis=0) / n
    scale = ((np.where(is_visible, matrix - mu, 0.0) ** 2).sum(axis=0) / n) ** 0.5
    return mu, np.where(scale >= 1e-6, scale, 1.0)


def context(values, mu, scale, device):
    visible = np.isfinite(values)
    values = np.where(visible, (values - mu) / scale, 0.0)
    x = torch.as_tensor(values, dtype=torch.float32, device=device)
    mask = torch.as_tensor(visible, dtype=torch.float32, device=device)
    empty_panel = x.new_zeros((len(x), PANEL_WIDTH))
    return torch.cat((x, empty_panel), dim=-1), torch.cat((mask, empty_panel), dim=-1)


def batches(n_rows, device, generator):
    permutation = torch.randperm(n_rows, device=device, generator=generator)
    n_batches = max(1, round(n_rows / BATCH_SIZE))
    return permutation.tensor_split(n_batches)


def fit(values, mask, labels, patient, seed, device):
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    classifier = MaskAwareClassifier(values.shape[1]).apply(init_dense).to(device)
    vae = ConditionalPanelVAE(values.shape[1]).apply(init_dense).to(device)
    label_count = torch.bincount(labels, weights=patient, minlength=N_CLASSES).clamp_min(1e-6)
    class_weight = patient.sum() / (N_CLASSES * label_count)
    classifier_opt = torch.optim.Adam(classifier.parameters(), lr=LEARNING_RATE, eps=1e-7)
    for _ in range(CLASSIFIER_EPOCHS):
        for indices in batches(len(values), device, generator):
            panel_rate = torch.rand(len(indices), 1, device=device, generator=generator) * 0.9 + 0.1
            full = torch.rand(len(indices), 1, device=device, generator=generator) < 0.3
            read = (torch.rand(len(indices), 1, device=device, generator=generator) < panel_rate) | full
            visible = mask[indices].clone()
            visible[:, -PANEL_WIDTH:] = read
            logit = classifier(values[indices], visible)
            target = labels[indices]
            loss = (F.cross_entropy(logit, target, reduction="none") * patient[indices] * class_weight[target]).mean()
            classifier_opt.zero_grad()
            loss.backward()
            classifier_opt.step()
    vae_opt = torch.optim.Adam(vae.parameters(), lr=LEARNING_RATE, eps=1e-7)
    for epoch in range(CVAE_EPOCHS):
        kl_weight = min(1.0, (epoch + 1) / 10.0) * 0.05
        for indices in batches(len(values), device, generator):
            visible = mask[indices]
            location, log_variance = vae.encode(values[indices], visible)
            noise = torch.randn(location.shape, device=device, generator=generator)
            prediction = vae.decode(location + noise * torch.exp(0.5 * log_variance), visible)
            reconstruction = (prediction - values[indices, -PANEL_WIDTH:]).square().mean(dim=1)
            kl = -0.5 * (1 + log_variance - location.square() - log_variance.exp()).mean(dim=1)
            loss = (patient[indices] * (reconstruction + kl_weight * kl)).mean()
            vae_opt.zero_grad()
            loss.backward()
            for parameter in vae.parameters():
                nn.utils.clip_grad_norm_(parameter, 1.0, error_if_nonfinite=True)
            vae_opt.step()
    return classifier.eval(), vae.eval()


def entropy(logits):
    log_probabilities = torch.log_softmax(logits, dim=-1)
    return -(log_probabilities.exp() * log_probabilities).sum(dim=-1)


@torch.inference_mode()
def score(classifier, vae, values, mask, seed):
    generator = torch.Generator(device=values.device).manual_seed(seed + 100)
    latent_noise = torch.randn((MC_SAMPLES, LATENT_WIDTH), device=values.device, generator=generator)
    panel_noise = 0.1 * torch.randn((MC_SAMPLES, PANEL_WIDTH), device=values.device, generator=generator)
    scores = []
    for history, visible in zip(values.split(32), mask.split(32)):
        prior_entropy = entropy(classifier(history, visible))
        location, log_variance = vae.encode(history, visible)
        latent = location[:, None, :] + log_variance[:, None, :].mul(0.5).exp() * latent_noise
        sampled_panel = vae.decode(latent, visible[:, None, :].expand(-1, MC_SAMPLES, -1)) + panel_noise
        read = torch.cat((history[:, None, :-PANEL_WIDTH].expand(-1, MC_SAMPLES, -1), sampled_panel), dim=-1)
        read_mask = visible[:, None, :].expand_as(read).clone()
        read_mask[:, :, -PANEL_WIDTH:] = 1
        # BatchNorm1d expects a flat row batch at inference.
        posterior_entropy = entropy(classifier(read.flatten(0, 1), read_mask.flatten(0, 1))).view(-1, MC_SAMPLES)
        scores.append(prior_entropy - posterior_entropy.mean(dim=1) - COST_LAMBDA * ACTION_COST)
    return torch.cat(scores).cpu().numpy()


def run(input_path, output_path, device):
    with np.load(input_path, allow_pickle=False) as data:
        x_train = np.asarray(data["x_train"], dtype=np.float64)
        y_train = np.asarray(data["y_train"], dtype=np.float64).reshape(-1)
        panel = np.asarray(data["panel_train"], dtype=np.float64)
        groups = data["group_train"].reshape(-1)
        evaluation = {split: data[f"x_{split}"] for split in ("dev", "outer") if f"x_{split}" in data}
    if panel.shape != (len(x_train), PANEL_WIDTH) or not np.isfinite(panel).all():
        raise ValueError("Need one complete three-electrolyte panel for each training row")
    if len(x_train) < 4 or len(y_train) != len(x_train) or not np.isfinite(y_train).all() or len(groups) != len(x_train):
        raise ValueError("Training features, BHB values and patient groups do not align")
    location, spread = scale_from_train(x_train)
    values, mask = context(x_train, location, spread, device)
    panel_mu, panel_scale = scale_from_train(panel)
    values[:, -PANEL_WIDTH:] = torch.as_tensor((panel - panel_mu) / panel_scale, dtype=values.dtype, device=device)
    classes = np.digitize(y_train, RISK_BINS)
    labels = torch.as_tensor(classes, dtype=torch.long, device=device)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    patient = torch.as_tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    contexts = {split: context(x, location, spread, device) for split, x in evaluation.items()}
    scores = {split: [] for split in contexts}
    for seed in SEEDS:
        classifier, vae = fit(values, mask, labels, patient, seed, device)
        for split, (x, visible) in contexts.items():
            scores[split].append(score(classifier, vae, x, visible, seed))
    result = {f"{split}_score": np.asarray(sub, dtype=np.float64).mean(axis=0) for split, sub in scores.items()}
    if "outer_score" not in result or any(not np.isfinite(sub).all() for sub in result.values()):
        raise ValueError("Missing or nonfinite baseline scores")
    np.savez_compressed(output_path, **result)
    print(json.dumps({
        "method": "EIG-Cost (panel-level BHB adaptation)",
        "author_commit": "da1d0ce86832a764ab7a5479f278839b9fd26f12",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu-smoke",
        "training_rows": len(x_train),
        "training_patients": len(counts),
        "evaluation_rows": {split: len(x) for split, x in evaluation.items()},
        "class_counts": np.bincount(classes, minlength=N_CLASSES).tolist(),
        "seeds": SEEDS,
        "mc_samples": MC_SAMPLES,
        "cost_lambda": COST_LAMBDA,
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.input, args.output, torch.device(args.device))
