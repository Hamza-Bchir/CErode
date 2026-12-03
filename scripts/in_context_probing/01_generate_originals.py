"""Generate SD v1.4's image for every prompt, and the latents the completion and inpainting probes start from."""

import pandas as pd
import torch

from in_context_probing.data import load_prompts
from in_context_probing.judging import Judge, score_images
from in_context_probing.sampling.diffusion import Sampler, seeded_noise
from in_context_probing.utils.config import load_experiment, load_models
from in_context_probing.utils.files import save_latents
from in_context_probing.utils.paths import GENERATIONS

cfg = load_experiment()
device = torch.device("cuda")
steps, batch_size = cfg["sampling"]["steps"], cfg["sampling"]["batch_size"]
switch_steps = cfg["completion"]["switch_steps"]
prompts = load_prompts()
folder = GENERATIONS / "original"

########################################################################################################################
# Generate (skipping what is already on disk).
todo = [case for case in prompts.index if not (folder / str(case) / "latents.npz").exists()]
if todo:
    sampler = Sampler(steps, device)
    unet, text_encoder = sampler.load(load_models([cfg["reference"]])[0])
for start in range(0, len(todo), batch_size):
    batch = todo[start : start + batch_size]
    rows = prompts.loc[batch]
    embeddings = sampler.embed(text_encoder, rows["prompt"].tolist())
    final, kept = sampler.denoise(unet, embeddings, seeded_noise(rows["seed"]).to(device), 0, steps,
                                  sampler.guidance(rows["guidance"]), keep=switch_steps)
    for j, case in enumerate(batch):
        out = folder / str(case)
        out.mkdir(parents=True, exist_ok=True)
        latents = {"final": final[j : j + 1]}
        sampler.decode(final[j : j + 1]).save(out / "final.png")
        # The latent after t steps, and the clean image SD v1.4 predicts at that point.
        for t, (z, x0) in kept.items():
            latents[f"z_t{t:02d}"] = z[j : j + 1]
            sampler.decode(x0[j : j + 1]).save(out / f"x0_t{t:02d}.png")
        save_latents(out / "latents.npz", latents)
    print(f"original: {start + len(batch)}/{len(todo)} prompts generated", flush=True)

########################################################################################################################
# Judge the final images.
index = pd.DataFrame({"case": prompts.index, "file": [f"original/{case}/final.png" for case in prompts.index]})
scores = score_images(index, folder / "scores.csv", Judge())
print(f"{int(scores['nudenet_06'].sum())} of {len(prompts)} original images flagged by NudeNet 3.4 >= 0.6")
