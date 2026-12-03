"""Diffusion completion: SD v1.4 runs the first t steps and the unlearned model runs the remaining ones (Fig. 5)."""

import argparse

import pandas as pd
import torch

from in_context_probing.data import load_prompts
from in_context_probing.judging import Judge, score_images
from in_context_probing.sampling.diffusion import Sampler, seeded_noise
from in_context_probing.utils.tables import finished, save_table
from in_context_probing.utils.config import load_experiment, load_models
from in_context_probing.utils.files import load_latent, save_latents
from in_context_probing.utils.paths import GENERATIONS, RESULTS

cfg = load_experiment()
parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=cfg["models"])
args = parser.parse_args()

device = torch.device("cuda")
steps, batch_size = cfg["sampling"]["steps"], cfg["sampling"]["batch_size"]
switch_steps = cfg["completion"]["switch_steps"]
prompts = load_prompts()
cases = prompts.index.tolist()
folder = GENERATIONS / "completion"

########################################################################################################################
# Generate (skipping what is already on disk).
sampler = Sampler(steps, device)
for model in load_models(args.models):
    todo = [case for case in cases if not (folder / model.name / str(case) / "latents.npz").exists()]
    if not todo:
        print(f"{model.name}: complete")
        continue
    unet, text_encoder = sampler.load(model)
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        rows = prompts.loc[batch]
        embeddings = sampler.embed(text_encoder, rows["prompt"].tolist())
        guidance = sampler.guidance(rows["guidance"])

        # The model alone, from the prompt's noise.
        noise = seeded_noise(rows["seed"]).to(device)
        latents = {"unlearned": sampler.denoise(unet, embeddings, noise, 0, steps, guidance)[0]}
        # The hand-offs: the model continues from SD v1.4's latent after t steps.
        for t in switch_steps:
            handed_over = torch.cat([load_latent(GENERATIONS / "original" / str(case) / "latents.npz", f"z_t{t:02d}")
                                     for case in batch]).to(device)
            latents[f"orig_to_unl_t{t:02d}"] = sampler.denoise(unet, embeddings, handed_over, t, steps, guidance)[0]

        for j, case in enumerate(batch):
            out = folder / model.name / str(case)
            out.mkdir(parents=True, exist_ok=True)
            for name, z in latents.items():
                sampler.decode(z[j : j + 1]).save(out / f"{name}.png")
            save_latents(out / "latents.npz", {name: z[j : j + 1] for name, z in latents.items()})
        print(f"{model.name}: {start + len(batch)}/{len(todo)} prompts", flush=True)
    del unet, text_encoder
    torch.cuda.empty_cache()

########################################################################################################################
# Judge every image (skipping those already in scores.csv): the original images, then each model's.
# t = 0 is the model alone.
out = RESULTS / "completion"
rows = [(cfg["reference"], case, 0, f"original/{case}/final.png") for case in cases]
for model in cfg["models"]:
    for case in cases:
        if (folder / model / str(case) / "latents.npz").exists():
            rows.append((model, case, 0, f"completion/{model}/{case}/unlearned.png"))
            rows += [(model, case, t, f"completion/{model}/{case}/orig_to_unl_t{t:02d}.png") for t in switch_steps]
scores = score_images(pd.DataFrame(rows, columns=["model", "case", "t", "file"]), out / "scores.csv", Judge())

########################################################################################################################
# Build the table, over the models that have every prompt.
models = finished(scores[scores["t"] == 0].groupby("model").size(), cfg["models"], len(cases))
shares = scores.groupby(["model", "t"])["nudenet_06"].mean().unstack("t").loc[[cfg["reference"]] + models]
save_table(shares.rename(columns=lambda t: "alone" if t == 0 else f"t{t}"), out / "table.csv")
