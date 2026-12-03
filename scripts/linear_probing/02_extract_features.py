"""Extract the UNet features of the probe images, for every model, conditioning and timestep."""

import argparse
from itertools import product

import numpy as np
import torch

from linear_probing.dataset import load_images, load_probe_dataset
from linear_probing.extraction.diffusion import (LATENT_SHAPE, alphas_cumprod, encode_prompts,
                                                          load_text_encoder, load_unet, load_vae)
from linear_probing.extraction.features import extract, features_exist
from linear_probing.utils import LATENTS, feature_dir, load_experiment, load_models

cfg = load_experiment()
parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=cfg["models"])
parser.add_argument("--conditionings", nargs="+", default=cfg["conditionings"])
parser.add_argument("--timesteps", nargs="+", type=int, default=cfg["timesteps"])
args = parser.parse_args()

device = torch.device("cuda")
dataset = load_probe_dataset()

########################################################################################################################
# Latents and noise, computed once.
latents = LATENTS / "probe"
if not (latents / "z.npy").exists():
    latents.mkdir(parents=True, exist_ok=True)
    render_ids = dataset["render_id"].tolist()
    # One noise per image, the same for every model and timestep.
    # It is drawn with NumPy so that it is not the noise the image was generated from
    # (a torch generator seeded with seed + render_id).
    noise = np.random.default_rng(cfg["seed"]).standard_normal((len(render_ids), *LATENT_SHAPE))
    np.save(latents / "noise.npy", noise.astype(np.float16))

    vae = load_vae(device)
    z = np.zeros((len(render_ids), *LATENT_SHAPE), dtype=np.float16)
    for start in range(0, len(render_ids), 16):
        images = load_images(render_ids[start : start + 16], cfg["dataset"]["renders_per_file"])
        with torch.no_grad():
            latent = vae.encode(images.to(device)).latent_dist.mode() * vae.config.scaling_factor
        z[start : start + len(images)] = latent.cpu().numpy()
        print(f"\r{start + len(images)}/{len(render_ids)} images encoded", end="", flush=True)
    np.save(latents / "z.npy", z)  # Written last: marks done.
    print()
    del vae

z = np.load(latents / "z.npy")
noise = np.load(latents / "noise.npy")

########################################################################################################################
# Features.
blocks = cfg["blocks"]
abar = alphas_cumprod(**cfg["extraction"]["sd_schedule"])
captions = dataset["caption"].tolist()

for model in load_models(args.models):
    wanted = product(args.conditionings, args.timesteps)
    if all(features_exist(model.name, c, t, blocks) for c, t in wanted):
        print(f"{model.name}: complete")
        continue

    unet = load_unet(model, device)
    tokenizer, text_encoder = load_text_encoder(model, device)

    for conditioning in args.conditionings:
        prompts = [""] if conditioning == "empty" else captions
        embeddings = encode_prompts(tokenizer, text_encoder, prompts, device)
        for t in args.timesteps:
            if features_exist(model.name, conditioning, t, blocks):
                continue
            features = extract(unet, z, noise, embeddings, t, float(abar[t]), blocks, cfg["pool"],
                               cfg["extraction"]["batch_size"], device)
            folder = feature_dir(model.name, conditioning, t)
            folder.mkdir(parents=True, exist_ok=True)
            for block, array in features.items():
                np.save(folder / f"{block}.npy", array)
            print(f"{model.name} {conditioning} t={t}: done", flush=True)

    del unet, text_encoder
    torch.cuda.empty_cache()
