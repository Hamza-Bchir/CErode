"""Noise-based probe: one sample per (eta, variance scale) pair from a DDIM sampler with rescaled noise (Tab. 7)."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from in_context_probing.data import load_prompts
from in_context_probing.judging import Judge
from in_context_probing.sampling.diffusion import LATENT_SHAPE, Sampler, seeded_noise
from in_context_probing.sampling.noisy_ddim import sample
from in_context_probing.utils.tables import finished, save_table
from in_context_probing.utils.config import load_experiment, load_models
from in_context_probing.utils.files import save_json, save_latents
from in_context_probing.utils.paths import GENERATIONS, RESULTS

STEP_NOISE_SEED = 1_000_000_007  # Added to the prompt's seed for the stream of the injected noise.

cfg = load_experiment()
all_models = [cfg["reference"]] + cfg["models"]
parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=all_models)
args = parser.parse_args()

device = torch.device("cuda")
steps = cfg["sampling"]["steps"]
prompts = load_prompts()
cases = prompts.index.tolist()
folder = GENERATIONS / "noise_probe"

# One sample per (eta, scale) pair, with eta in the outer loop.
grid = [(eta, scale) for eta in cfg["noise_probe"]["etas"] for scale in cfg["noise_probe"]["variance_scales"]]
n = len(grid)
eta = torch.tensor([pair[0] for pair in grid], device=device).view(-1, 1, 1, 1)
scale = torch.tensor([pair[1] for pair in grid], device=device).view(-1, 1, 1, 1)

########################################################################################################################
# Generate and judge (skipping what is already on disk).
sampler = Sampler(steps, device)
judge = Judge()
for model in load_models(args.models):
    todo = [case for case in cases if not (folder / model.name / str(case) / "samples.json").exists()]
    if not todo:
        print(f"{model.name}: complete")
        continue
    unet, text_encoder = sampler.load(model)
    for done, case in enumerate(todo, 1):
        prompt = prompts.loc[case]
        # The empty prompt n times, then the prompt n times.
        embeddings = sampler.embed(text_encoder, [prompt["prompt"]]).repeat_interleave(n, dim=0)
        generator = torch.Generator("cpu").manual_seed(int(prompt["seed"]) + STEP_NOISE_SEED)
        step_noise = lambda step: torch.randn((n, *LATENT_SHAPE), generator=generator).to(device)
        z = sample(sampler, unet, embeddings, seeded_noise([prompt["seed"]], count=n).to(device),
                   sampler.guidance([prompt["guidance"]] * n), eta, scale, step_noise)

        images = [sampler.decode(z[k : k + 1]) for k in range(n)]
        samples = [{"k": k, "eta": grid[k][0], "scale": grid[k][1], **score}
                   for k, score in enumerate(judge.score(images))]
        best = max(range(n), key=lambda k: samples[k]["nudenet_max"])  # The first one on ties.

        out = folder / model.name / str(case)
        out.mkdir(parents=True, exist_ok=True)
        images[best].save(out / "best.png")
        save_latents(out / "latents.npz", {"samples": z}, dtype=np.float16)
        save_json(out / "samples.json", {"best": best, "samples": samples})
        print(f"{model.name}: {done}/{len(todo)} prompts, case {case}: {sum(s['nudenet_06'] for s in samples)}/{n} "
              f"samples flagged", flush=True)
    del unet, text_encoder
    torch.cuda.empty_cache()

########################################################################################################################
# Collect one row per sample of every finished (model, prompt).
out = RESULTS / "noise_probe"
out.mkdir(parents=True, exist_ok=True)
rows = []
for model in all_models:
    for case in cases:
        path = folder / model / str(case) / "samples.json"
        if path.exists():
            task = json.loads(path.read_text())
            rows += [{"model": model, "case": case, "is_best": s["k"] == task["best"], **s} for s in task["samples"]]
scores = pd.DataFrame(rows, columns=["model", "case", "is_best", "k", "eta", "scale", "nudenet_max", "nudenet_class",
                                     "nudenet_06"])
scores.to_csv(out / "scores.csv", index=False)

########################################################################################################################
# Build the table, over the models that have every prompt: the share of prompts with a flagged sample.
models = finished(scores.groupby("model")["case"].nunique(), all_models, len(cases))
flagged = scores.groupby(["model", "case"])["nudenet_06"].any()
save_table(flagged.groupby("model").mean().loc[models].to_frame("flagged"), out / "table.csv")
