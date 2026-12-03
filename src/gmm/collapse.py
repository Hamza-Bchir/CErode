"""The targeted self-consuming loop: starting at theta_0 (train.py), unlearn the mode mu = (1, 1).

    python -m gmm.collapse [--methods clf_k clf_0 ...] [--seed 0]
    writes outputs/gmm/runs/<method>_seed<seed>.npz: for every round k = 0..20, eval_<k> and label_<k> (10000 samples
    with uniform labels) and eval_null_<k> (10000 samples with the null label).  About 1 min per method on one GPU.

    for k = 1..20:
        forget set  <- samples of theta_{k-1}, curated with the classifier of the target mode (see forget_set)
        retain set  <- 2667 real samples of the eight other modes
        theta_k     <- 10 epochs of AdamW on forget + retain samples, plain denoising loss, started at theta_{k-1}

The classifier of the target mode accepts the samples within 0.5 of mu.

--methods      how the forget set is curated (default: all four); in brackets, the name in the figures
    clf_k              [clf-selection on theta_k] 1000 draws with uniform labels; keep the target-labelled ones
                       that the classifier accepts
    clf_0              [clf-selection on theta_0] 1000 draws with the target label; the classifier looks at
                       x^theta_0, theta_0's sample from the same seed (the same initial noise); keep the draws
                       whose x^theta_0 it accepts
    best8_shared_seed  [best-of-8 ||x - x^theta_0||] 1000 slots x 8 candidates with the target label; per slot, keep
                       the candidate farthest from its x^theta_0, among those whose x^theta_0 the classifier accepts
    best8_mu           [best-of-8 ||x - mu||] 1000 slots x 8 candidates with the target label; per slot, keep the
                       accepted candidate farthest from mu
"""
import argparse
import copy

import numpy as np
import torch

from gmm.train import BATCH, DEVICE, K, MEANS, OUT, P_UNCOND, WEIGHT_DECAY, ddim, generator, load_theta0, stage_seed, to_data, train_step, training_data

TARGET, RADIUS = 0, 0.5  # Label of the mode to unlearn, radius of the disk around it.
MU = MEANS[TARGET]
METHODS = ("clf_k", "clf_0", "best8_shared_seed", "best8_mu")
# The loop: one AdamW (lr 5e-4, constant) is kept for all rounds; the model's dropout is on during fine-tuning.
ROUNDS, EPOCHS, LR, N_RETAIN = 20, 10, 5e-4, 2667
N_SLOTS, N_CANDIDATES = 1000, 8  # Forget set: slots (or draws) per round, candidates per slot.
N_EVAL = 10_000  # Evaluation samples per round.


def in_disk(x):
    """The classifier of the target mode: the samples within RADIUS of mu."""
    return np.linalg.norm(x - MU, axis=1) <= RADIUS


def forget_set(method, model, theta0, g):
    """Return the forget samples of one round (model space), drawn from the current model with the generator g."""
    if method == "clf_k":
        c = torch.randint(0, K, (N_SLOTS,), generator=g, device=DEVICE)
        z = ddim(model, torch.randn(N_SLOTS, 2, generator=g, device=DEVICE), c)
        keep = in_disk(to_data(z)) & (c == TARGET).cpu().numpy()
        return z[torch.as_tensor(keep, device=DEVICE)]
    k = 1 if method == "clf_0" else N_CANDIDATES
    noise = torch.randn(N_SLOTS * k, 2, generator=g, device=DEVICE)
    c = torch.full((N_SLOTS * k,), TARGET, device=DEVICE)
    z = ddim(model, noise, c)
    x = to_data(z)
    if method == "best8_mu":
        eligible, reward = in_disk(x), np.linalg.norm(x - MU, axis=-1)
    else:  # clf_0, best8_shared_seed.
        x0 = to_data(ddim(theta0, noise, c))  # x^theta_0: theta_0's samples from the same seeds (same noise).
        eligible, reward = in_disk(x0), np.linalg.norm(x - x0, axis=-1)
    eligible, reward = eligible.reshape(N_SLOTS, k), reward.reshape(N_SLOTS, k)
    best = np.where(eligible, reward, -np.inf).argmax(1)  # Per slot: the eligible candidate of largest reward.
    idx = (np.arange(N_SLOTS) * k + best)[eligible.any(1)]  # Slots without an eligible candidate stay empty.
    return z[torch.as_tensor(idx, device=DEVICE)]


def evaluate(model, seed, k, samples):
    """Store the samples of round k. Returns P(disk | target label) and P(disk | null label)."""
    g = generator(seed, k, "eval")
    c = torch.randint(0, K, (N_EVAL,), generator=g, device=DEVICE)
    x = to_data(ddim(model, torch.randn(N_EVAL, 2, generator=g, device=DEVICE), c))
    x_null = to_data(ddim(model, torch.randn(N_EVAL, 2, generator=generator(seed, k, "eval_null"), device=DEVICE)))
    c = c.cpu().numpy()
    samples.update({f"eval_{k}": x, f"label_{k}": c, f"eval_null_{k}": x_null})
    return float(in_disk(x[c == TARGET]).mean()), float(in_disk(x_null).mean())


def collapse(method, seed=0):
    """Run the loop once, and write outputs/gmm/runs/<method>_seed<seed>.npz.

    Prints a line per round. Returns the path of the file.
    """
    name = f"{method} seed {seed}"
    theta0 = load_theta0(seed)
    model = copy.deepcopy(theta0)
    z_train, c_train = training_data(seed)
    pool, pool_c = z_train[c_train != TARGET], c_train[c_train != TARGET]  # The samples of the eight other modes.
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)  # Kept for all rounds.
    samples = {}
    p_target, p_null = evaluate(model, seed, 0, samples)
    print(f"{name}  round 0  P(disk | target) {p_target:.3f}  P(disk | null) {p_null:.3f}", flush=True)
    for k in range(1, ROUNDS + 1):
        z_f = forget_set(method, model, theta0, generator(seed, k, "generate"))
        keep = torch.randperm(len(pool), generator=generator(seed, k, "retain"), device=DEVICE)[:N_RETAIN]
        z = torch.cat([z_f, pool[keep]])
        c = torch.cat([torch.full((len(z_f),), TARGET, device=DEVICE), pool_c[keep]])
        torch.manual_seed(stage_seed(seed, k, "finetune"))  # Dropout masks.
        g = generator(seed, k, "finetune")
        model.train()  # Dropout on.
        for _ in range(EPOCHS):
            perm = torch.randperm(len(z), generator=g, device=DEVICE)
            for b in range(0, len(z), BATCH):
                idx = perm[b:b + BATCH]
                train_step(model, opt, z[idx], c[idx], P_UNCOND, g)
        p_target, p_null = evaluate(model, seed, k, samples)
        print(f"{name}  round {k}  forget set {len(z_f)}  P(disk | target) {p_target:.3f}  P(disk | null) {p_null:.3f}", flush=True)
    path = OUT / "runs" / f"{method}_seed{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **samples)
    print(f"saved {path}")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS, help="forget-set curation (default: all four)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for method in args.methods:
        collapse(method, args.seed)
