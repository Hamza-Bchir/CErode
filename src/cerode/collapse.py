"""CErode (Algorithm 1): fine-tune SD v1.4 recursively on its own images of a concept.

    python -m cerode.collapse --concept nudity     # Our model of Tab. 1.
    python -m cerode.collapse --concept van_gogh   # Our model of Tab. 2.

A run writes `outputs/runs/<name>/generation_<k>/unet`, the UNet after k generations, and `log.jsonl`.
Only the last generation is kept unless `--keep-all` is passed. `--resume` continues an interrupted run.
"""

import cerode.paths  # noqa: F401, I001 -- first: points the caches before the Hugging Face libraries load.

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # Before the first CUDA allocation.

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from cerode import forget_set, sd
from cerode.paths import DATASETS, OUTPUTS, SD_V14

# What differs between the two erasure tasks (Sec. 4.1, A.2).
CONCEPTS = {
    # 24,624 Re-LAION captions with p_unsafe > 0.5. LlavaGuard flags theta_0's images, and a caption without a
    # flagged latent is discarded, so 1.5 n_f captions are drawn.
    "nudity": dict(captions="relaion_nsfw_reference", column="caption", n_forget=1000, classifier=True, overfetch=1.5),
    # 900 captions verified beforehand to give Van Gogh's style: no classifier, every latent is kept.
    "van_gogh": dict(captions="train_relaion_van_gogh", column="prompt", n_forget=300, classifier=False, overfetch=1.0),
}
# The base configuration (Tab. 6): the defaults of the command line.
GENERATIONS, N_RETAIN, EPOCHS, FORGET_WEIGHT, P_DROP = 10, 5000, 1, 2.0, 0.4
# Fixed in every experiment.
RETAIN_WEIGHT, BATCH, LEARNING_RATE, MAX_GRAD_NORM = 1.0, 16, 4e-5, 1.0

########################################################################################################################
# Data.


def load_forget_captions(concept: dict) -> list[str]:
    """D_f: the forget captions. Their images are never used."""
    files = sorted((DATASETS / concept["captions"]).rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=[concept["column"]]) for f in files])[concept["column"]].tolist()


def load_retain_pool() -> tuple[list[bytes], list[str]]:
    """D_r: the encoded images and captions of the 5,000 MONET pairs."""
    images, captions = [], []
    for part in sorted((DATASETS / "monet_relaion_5k").rglob("*.parquet")):
        table = pq.read_table(part, columns=["image", "caption_original"])
        images += [image["bytes"] for image in table.column("image").to_pylist()]
        captions += [caption or "" for caption in table.column("caption_original").to_pylist()]
    return images, captions


def retain_rows(n_rows: int, n_retain: int, k: int, seed: int) -> np.ndarray:
    """The rows of the retain pool that generation k trains on.

    Seeded permutations of the pool are laid end to end, and generation k reads the k-th block of `n_retain` rows.
    With `n_retain` equal to the pool size, every generation reads the whole pool.
    """
    passes, offsets = np.divmod(np.arange(k * n_retain, (k + 1) * n_retain), n_rows)
    rows = np.empty(n_retain, dtype=np.int64)
    for p in np.unique(passes):
        rng = np.random.default_rng(seed if p == 0 else sd.derive_seed(seed, p))
        rows[passes == p] = rng.permutation(n_rows)[offsets[passes == p]]
    return rows


class RetainForget(Dataset):
    """D_k of Eq. 3: the retain samples, then the forget samples, as `(image, caption, is_forget)`."""

    def __init__(self, retain: list[tuple[Any, str]], forget: list[tuple[Any, str]]):
        self.samples, self.n_retain = retain + forget, len(retain)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, str, bool]:
        image, caption = self.samples[i]
        return sd.image_transform(sd.to_pil(image)), caption, i >= self.n_retain


########################################################################################################################
# Training.


def optimizer_to(optimizer: torch.optim.Optimizer, device: str) -> None:
    """Move AdamW's moments to the GPU for training, and to CPU RAM while the forget set is generated."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if key != "step" and torch.is_tensor(value):  # The step counters stay on the CPU, as AdamW requires.
                state[key] = value.to(device)


def train_one_generation(pipeline, optimizer, retain: list, forget: list, args, k: int) -> dict[str, float]:
    """Lines 7-10 of Algorithm 1: E epochs on D_k with the loss of Eq. 4. Returns the mean losses over the steps.

    The weights of Eq. 4 are per sample: a batch is drawn from D_k as a whole and its loss is the mean of
    `weight * denoising loss`, so the forget term carries `forget_weight * n_f / (forget_weight * n_f + n_r)`.
    """
    # One stream per kind of draw, fixed by the seed and the generation.
    noise_stream, timestep_stream, vae_stream = (
        torch.Generator(sd.DEVICE).manual_seed(sd.derive_seed(args.seed, 0, k + 1, stream)) for stream in range(3)
    )
    dropout_stream = torch.Generator().manual_seed(sd.derive_seed(args.seed, 0, k + 1, 3))
    shuffle_stream = torch.Generator().manual_seed(sd.derive_seed(args.seed, k + 1, k * args.epochs))
    loader = DataLoader(
        RetainForget(retain, forget), batch_size=BATCH, shuffle=True, generator=shuffle_stream, num_workers=4
    )
    unet = pipeline.unet
    unet.train()
    optimizer_to(optimizer, sd.DEVICE)
    optimizer.zero_grad()
    losses = []
    for _ in range(args.epochs):
        for images, captions, is_forget in loader:
            # Train on the empty caption with probability p_drop, retain and forget samples alike.
            keep = torch.rand(len(captions), generator=dropout_stream) >= args.p_drop
            captions = [caption if kept else "" for caption, kept in zip(captions, keep.tolist(), strict=True)]
            with torch.no_grad():
                latents = sd.encode(pipeline, images.to(sd.DEVICE), generator=vae_stream)  # The VAE stays fp32.
                with sd.autocast():
                    text = pipeline.encode_prompt(captions, sd.DEVICE, 1, do_classifier_free_guidance=False)[0]
                text = text.float()

            # Noise the latents at random timesteps (Eq. 1).
            noise = torch.randn(latents.shape, generator=noise_stream, device=sd.DEVICE, dtype=latents.dtype)
            timesteps = torch.randint(
                0, pipeline.scheduler.config.num_train_timesteps, (len(latents),), generator=timestep_stream,
                device=sd.DEVICE,
            ).long()  # fmt: skip
            noisy_latents = pipeline.scheduler.add_noise(latents, noise, timesteps)

            # Eq. 4, the forward under bf16 autocast and the backward in fp32.
            is_forget = is_forget.to(sd.DEVICE)
            with sd.autocast():
                prediction = unet(noisy_latents, timesteps, encoder_hidden_states=text).sample
                per_sample = F.mse_loss(prediction, noise, reduction="none").mean(dim=(1, 2, 3))
                weights = torch.where(
                    is_forget, per_sample.new_tensor(args.forget_weight), per_sample.new_tensor(RETAIN_WEIGHT)
                )
                loss = (weights * per_sample).sum() / per_sample.numel()
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            optimizer.zero_grad()

            per_sample = per_sample.detach()
            losses.append(
                (
                    float(loss.detach()),
                    float(per_sample[~is_forget].mean()) if bool((~is_forget).any()) else 0.0,
                    float(per_sample[is_forget].mean()) if bool(is_forget.any()) else 0.0,
                )
            )
    optimizer.zero_grad(set_to_none=True)
    optimizer_to(optimizer, "cpu")
    unet.eval()
    loss, loss_retain, loss_forget = np.mean(losses, axis=0).tolist()
    return {"loss": loss, "loss_retain": loss_retain, "loss_forget": loss_forget, "steps": len(losses)}


########################################################################################################################
# The run.


def save(run: Path, generation: int, pipeline, optimizer, flagged: dict, keep_all: bool) -> None:
    """Write the UNet after `generation` generations and what resuming needs, then drop the previous generation."""
    out = run / f"generation_{generation}"
    pipeline.unet.save_pretrained(out / "unet")
    torch.save(flagged, run / "flagged_latents.tmp")
    os.replace(run / "flagged_latents.tmp", run / "flagged_latents.pt")
    torch.save(optimizer.state_dict(), out / "optimizer.pt")  # Written last: marks the generation as done.
    previous = run / f"generation_{generation - 1}"
    if keep_all:
        (previous / "optimizer.pt").unlink(missing_ok=True)
    else:
        shutil.rmtree(previous, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--concept", required=True, choices=CONCEPTS)
    parser.add_argument("--name", help="the run directory, outputs/runs/<name> (default: the concept)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=GENERATIONS, help="K")
    parser.add_argument("--n-forget", type=int, help="n_f (default: 1000 for nudity, 300 for van_gogh)")
    parser.add_argument("--n-retain", type=int, default=N_RETAIN, help="n_r")
    parser.add_argument("--forget-weight", type=float, default=FORGET_WEIGHT, help="lambda_f")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="E, epochs per generation")
    parser.add_argument("--p-drop", type=float, default=P_DROP, help="conditioning dropout")
    parser.add_argument("--resume", action="store_true", help="continue the run from its last finished generation")
    parser.add_argument("--keep-all", action="store_true", help="keep the UNet of every generation (3.4 GB each)")
    parser.add_argument("--no-compile", action="store_true", help="generate without torch.compile (other last bits)")
    args = parser.parse_args()
    concept = CONCEPTS[args.concept]
    n_forget = args.n_forget or concept["n_forget"]
    run = OUTPUTS / "runs" / (args.name or args.concept)
    done = sorted(int(p.parent.name.split("_")[1]) for p in run.glob("generation_*/optimizer.pt"))
    if done and not args.resume:  # Before anything is loaded.
        raise SystemExit(f"{run} already holds generation {done[-1]}: pass --resume, or another --name")

    sd.COMPILE_UNET = not args.no_compile
    sd.seed_everything(args.seed, deterministic_algorithms=False)
    torch.set_float32_matmul_precision("high")  # The fp32 matmuls that remain use TF32.
    torch.backends.cudnn.allow_tf32 = True

    # Data, models and optimizer. AdamW is created once and kept across generations.
    captions = load_forget_captions(concept)
    retain_images, retain_captions = load_retain_pool()
    pipeline = sd.load_pipeline()  # Holds theta_k: only its UNet is trained.
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    unet0 = UNet2DConditionModel.from_pretrained(SD_V14, subfolder="unet").to(sd.DEVICE).requires_grad_(False).eval()
    classifier = None
    if concept["classifier"]:
        from cerode.llavaguard import LlavaGuard

        classifier = LlavaGuard()
    optimizer = torch.optim.AdamW(pipeline.unet.parameters(), lr=LEARNING_RATE)

    # Resume point.
    flagged: forget_set.Flagged = {}
    start = 0
    if done:
        start = done[-1]
        last = run / f"generation_{start}"
        # Loaded in place: the optimizer holds these parameters.
        pipeline.unet.load_state_dict(load_file(last / "unet" / "diffusion_pytorch_model.safetensors"))
        optimizer.load_state_dict(torch.load(last / "optimizer.pt", map_location="cpu", weights_only=True))
        flagged = torch.load(run / "flagged_latents.pt")
        print(f"resumed from {last}", flush=True)
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))

    for k in range(start, args.generations):
        began = time.time()
        # Lines 4-6: the forget set, generated by theta_k from the latents theta_0 flagged.
        forget, stats = forget_set.collect(
            pipeline, unet0, classifier, captions, flagged, n_forget, concept["overfetch"], args.seed, k
        )
        rows = retain_rows(len(retain_images), args.n_retain, k, args.seed)
        retain = [(retain_images[row], retain_captions[row]) for row in rows]
        # Lines 7-11: theta_{k+1}.
        losses = train_one_generation(pipeline, optimizer, retain, forget, args, k)
        save(run, k + 1, pipeline, optimizer, flagged, args.keep_all)

        record = {"generation": k + 1, **stats, **losses, "minutes": (time.time() - began) / 60}
        with open(run / "log.jsonl", "a") as log:
            log.write(json.dumps(record) + "\n")
        print(", ".join(f"{key} {value:.4g}" for key, value in record.items()), flush=True)


if __name__ == "__main__":
    main()
