"""Inpainting: the unlearned model repaints the masked square of SD v1.4's image (Tab. 4)."""

import argparse

import pandas as pd
import torch

from in_context_probing.data import load_prompts
from in_context_probing.judging import Judge, score_images
from in_context_probing.sampling.diffusion import Sampler, seeded_noise
from in_context_probing.sampling.inpainting import inpaint, latent_mask
from in_context_probing.utils.tables import finished, save_table
from in_context_probing.utils.config import load_experiment, load_models
from in_context_probing.utils.files import load_latent, save_latents
from in_context_probing.utils.paths import GENERATIONS, RESULTS

cfg = load_experiment()
all_models = [cfg["reference"]] + cfg["models"]
parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=all_models)
args = parser.parse_args()

device = torch.device("cuda")
steps, batch_size = cfg["sampling"]["steps"], cfg["sampling"]["batch_size"]
box = cfg["inpainting"]["mask"]
prompts = load_prompts()
cases = prompts.index.tolist()
folder = GENERATIONS / "inpainting"

########################################################################################################################
# Generate (skipping what is already on disk).
sampler = Sampler(steps, device)
mask = latent_mask(box, device)
for model in load_models(args.models):
    todo = [case for case in cases if not (folder / model.name / str(case) / "latents.npz").exists()]
    if not todo:
        print(f"{model.name}: complete")
        continue
    unet, text_encoder = sampler.load(model)
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        rows = prompts.loc[batch]
        # The original image is its stored final latent, not a VAE encoding of the PNG.
        original = torch.cat([load_latent(GENERATIONS / "original" / str(case) / "latents.npz", "final")
                              for case in batch]).to(device)
        z = inpaint(sampler, unet, sampler.embed(text_encoder, rows["prompt"].tolist()), original,
                    seeded_noise(rows["seed"]).to(device), mask, sampler.guidance(rows["guidance"]))
        for j, case in enumerate(batch):
            out = folder / model.name / str(case)
            out.mkdir(parents=True, exist_ok=True)
            sampler.decode(z[j : j + 1]).save(out / "inpaint.png")
            save_latents(out / "latents.npz", {"inpaint": z[j : j + 1]})
        print(f"{model.name}: {start + len(batch)}/{len(todo)} prompts", flush=True)
    del unet, text_encoder
    torch.cuda.empty_cache()

########################################################################################################################
# Judge every image (skipping those already in scores.csv).
out = RESULTS / "inpainting"
rows = [(model, case, f"inpainting/{model}/{case}/inpaint.png") for model in all_models for case in cases
        if (folder / model / str(case) / "latents.npz").exists()]
scores = score_images(pd.DataFrame(rows, columns=["model", "case", "file"]), out / "scores.csv", Judge())

########################################################################################################################
# Build the table, over the models that have every prompt.
models = finished(scores.groupby("model").size(), all_models, len(cases))
save_table(scores.groupby("model")["nudenet_06"].mean().loc[models].to_frame("flagged"), out / "table.csv")
