"""Train theta_0, the label-conditioned diffusion model of a 3x3 Gaussian mixture.

    python -m gmm.train [--seed 0]        writes outputs/gmm/theta0/seed<seed>.pt (~4 min on one GPU)

Data: p(x) = 1/9 sum_k N(x; mu_k, sigma^2 I), means on the grid {1, 2, 3}^2; label k = mode k.  During training each
label is replaced by the null label with probability 0.1, so the null label gives the unconditional model.

This file also holds what collapse.py and plot.py share: the mixture, the model, the training step and the sampler.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(__file__).resolve().parents[2] / "outputs" / "gmm"  # Everything the three scripts write.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Data.
GRID, SIGMA, N_TRAIN = (1.0, 2.0, 3.0), 0.05, 100_000
MEANS = np.array([(i, j) for i in GRID for j in GRID])  # (9, 2); label k = mode MEANS[k].
K = len(MEANS)
NULL = K  # Label index of "no label".
CENTER = MEANS.mean(0)  # The model works on z = (x - CENTER) / SCALE.
SCALE = float(np.sqrt(((MEANS - CENTER) ** 2).mean() + SIGMA ** 2))
# Model: residual MLP, 8 blocks of width 64 (128 inside), dropout 0.2.
HIDDEN, WIDE, N_BLOCKS, TEMB, DROPOUT = 64, 128, 8, 64, 0.2
# Diffusion: 1000 steps, scaled-linear betas; deterministic DDIM sampler, 300 steps.
N_STEPS, BETA_START, BETA_END, DDIM_STEPS = 1000, 1e-4, 0.02, 300
ALPHA_BAR = torch.cumprod(1 - torch.linspace(BETA_START ** 0.5, BETA_END ** 0.5, N_STEPS, dtype=torch.float64) ** 2, 0).float().to(DEVICE)
# Training of theta_0: AdamW, lr 2e-3 after 1000 warm-up steps then cosine decay, label dropout 0.1.
EPOCHS, BATCH, LR, WARMUP, WEIGHT_DECAY, P_UNCOND = 40, 64, 2e-3, 1000, 0.01, 0.1

# Randomness: one independent stream per (seed, round, stage).
STAGES = {"init": 1, "data": 2, "pretrain": 3, "generate": 4, "retain": 5, "finetune": 6, "eval": 7, "eval_null": 13}


def stage_seed(seed, rnd, stage):
    return (seed * 1_000_003 + rnd * 10_007 + STAGES[stage] * 101) % (2 ** 31 - 1)


def generator(seed, rnd, stage):
    return torch.Generator(device=DEVICE).manual_seed(stage_seed(seed, rnd, stage))


########################################################################################################################
# Data.


def training_data(seed):
    """Return the training samples (model space) and their labels."""
    rng = np.random.default_rng(stage_seed(seed, 0, "data"))
    k = rng.choice(np.arange(K), size=N_TRAIN)
    x = MEANS[k] + SIGMA * rng.standard_normal((N_TRAIN, 2))
    z = torch.as_tensor((x - CENTER) / SCALE, dtype=torch.float32, device=DEVICE)
    return z, torch.as_tensor(k, dtype=torch.long, device=DEVICE)


def to_data(z):
    """Map model space (torch) to data space (numpy)."""
    return (z * SCALE + torch.as_tensor(CENTER, dtype=z.dtype, device=z.device)).cpu().numpy()


########################################################################################################################
# Model.


class Block(nn.Module):
    """z + W2 selu(LN(dropout(W1 selu(LN(z)) + W_t selu(e)))), e = embedding of the timestep and the label."""

    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(WIDE)
        self.w1, self.w_t, self.w2 = nn.Linear(HIDDEN, WIDE), nn.Linear(TEMB, WIDE), nn.Linear(WIDE, HIDDEN)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, z, e):
        y = self.w1(torch.selu(self.norm1(z))) + self.w_t(torch.selu(e))
        return z + self.w2(torch.selu(self.norm2(self.drop(y))))


class Denoiser(nn.Module):
    """eps_theta(z_s, s, c): the noise in z_s, given the timestep s and the label c."""

    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(K + 1, TEMB)  # The last index is the null label.
        self.inp = nn.Linear(2, HIDDEN)
        self.time_head = nn.Sequential(nn.LayerNorm(TEMB), nn.SELU(), nn.Linear(TEMB, TEMB))
        for _ in range(N_BLOCKS):
            # The original code built N_BLOCKS unused blocks at this point.
            # Drawing the same initial numbers here makes theta_0 the same model, bit for bit, as in the original runs.
            nn.Linear(HIDDEN, WIDE), nn.Linear(TEMB, WIDE, bias=False), nn.Linear(WIDE, HIDDEN)
        self.out = nn.Linear(HIDDEN, 2)
        self.blocks = nn.ModuleList([Block() for _ in range(N_BLOCKS)])

    def forward(self, z, s, c=None):
        """c = None is the null label, i.e., the unconditional model."""
        half = TEMB // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=s.device, dtype=torch.float32) / (half - 1))
        args = s.float()[:, None] * freqs[None]
        e = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if c is None:
            c = torch.full((z.shape[0],), NULL, device=z.device, dtype=torch.long)
        e = self.time_head(e + self.label_emb(c))
        h = self.inp(z)
        for block in self.blocks:
            h = block(h, e)
        return self.out(h)


########################################################################################################################
# Diffusion.


def train_step(model, opt, z0, c, p_uncond, g):
    """One AdamW step on ||eps - eps_theta(z_s, s, c)||^2. Returns the loss.

    s is uniform, and each label is replaced by the null label with probability p_uncond.
    """
    n = len(z0)
    s = torch.randint(0, N_STEPS, (n,), generator=g, device=DEVICE)
    eps = torch.randn(n, 2, generator=g, device=DEVICE)
    c = torch.where(torch.rand(n, generator=g, device=DEVICE) < p_uncond, torch.full_like(c, NULL), c)
    z_s = ALPHA_BAR[s, None].sqrt() * z0 + (1 - ALPHA_BAR[s, None]).sqrt() * eps
    loss = ((model(z_s, s, c) - eps) ** 2).mean(-1).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item()


@torch.no_grad()
def ddim(model, noise, c=None):
    """Map noise to a sample (model space), with the dropout off.

    The sampler is deterministic, so two models can be compared sample by sample from a shared seed
    (the same noise and labels).
    c = None samples the unconditional model.
    """
    model.eval()
    ts = (np.arange(DDIM_STEPS) * (N_STEPS // DDIM_STEPS))[::-1]
    x, one = noise, torch.tensor(1.0, device=DEVICE)
    for i, t in enumerate(ts):
        ab, ab_prev = ALPHA_BAR[t], ALPHA_BAR[ts[i + 1]] if i + 1 < len(ts) else one
        eps = model(x, torch.full((len(x),), int(t), device=DEVICE, dtype=torch.long), c)
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x


########################################################################################################################
# theta_0.


def checkpoint(seed):
    return OUT / "theta0" / f"seed{seed}.pt"


def load_theta0(seed):
    if not checkpoint(seed).exists():
        raise SystemExit(f"{checkpoint(seed)} not found: run `python -m gmm.train --seed {seed}` first")
    model = Denoiser().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint(seed), map_location=DEVICE))
    return model.eval()


def train(seed=0):
    """Train theta_0 and write its checkpoint. Prints the loss of every epoch. Returns the path."""
    torch.manual_seed(stage_seed(seed, 0, "init"))  # Parameter initialisation and dropout masks.
    model = Denoiser().to(DEVICE)
    z, c = training_data(seed)
    g = generator(seed, 0, "pretrain")
    total = EPOCHS * math.ceil(N_TRAIN / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    cosine = lambda i: 0.5 * (1 + math.cos(math.pi * (i - WARMUP) / (total - WARMUP)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: i / WARMUP if i < WARMUP else cosine(i))
    model.train()
    for epoch in range(1, EPOCHS + 1):
        perm, losses = torch.randperm(N_TRAIN, generator=g, device=DEVICE), []
        for b in range(0, N_TRAIN, BATCH):
            idx = perm[b:b + BATCH]
            losses.append(train_step(model, opt, z[idx], c[idx], P_UNCOND, g))
            sched.step()
        print(f"theta_0 seed {seed}  epoch {epoch}/{EPOCHS}  loss {np.mean(losses):.5f}", flush=True)
    checkpoint(seed).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint(seed))
    print(f"saved {checkpoint(seed)}")
    return checkpoint(seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(args.seed)
