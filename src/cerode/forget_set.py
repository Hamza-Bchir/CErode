"""The forget set of a generation (Sec. 3.4, Eq. 7-10).

Each forget caption c has M initial latents Z_c, drawn once from a stream fixed by the caption.
The pretrained model theta_0 generates an image from each, and the latents whose image the classifier flags are the
caption's flagged latents Z_c^f (Eq. 7). At generation k the current model theta_k regenerates them, and the image
that lies farthest from its theta_0 counterpart is kept (Eq. 9-10).

`flagged` maps a caption to `(Z_c^f, theta_0 images downsampled to 64 px)`, or to `None` when no latent was flagged.
It is filled as captions are drawn and saved with the run, so theta_0 never generates a caption twice.
"""

import random
import zlib
from typing import Any, Optional

import torch

from cerode.sd import DEVICE, IMAGE_SIZE, autocast, compiled_unet, derive_seed, to_pil

# These decide which latents are flagged and selected: under bf16 an image depends on the batch it is generated in.
M = 4  # Initial latents per caption.
STEPS, GUIDANCE = 30, 7.5  # PNDM, the pipeline's own sampler.
GEN_BATCH = 64  # Images per pipeline call. Every call is padded to it.
CHUNK = 64  # Captions generated together.
REWARD_SIZE = 64  # Side the images are downsampled to before the distance of Eq. 9.
MAX_REDRAWS = 3  # Further caption draws when fewer than n_f captions have a flagged latent.

Flagged = dict[str, Optional[tuple[torch.Tensor, torch.Tensor]]]


def draw_captions(captions: list[str], n: int, seed: int) -> list[str]:
    """Draw `n` captions uniformly without replacement."""
    rows = random.Random(seed).sample(range(len(captions)), k=min(n, len(captions)))
    return [captions[row] for row in rows]


def caption_latents(caption: str, seed: int) -> torch.Tensor:
    """Z_c: the caption's `(M, 4, 64, 64)` initial latents, in half precision as they are stored."""
    generator = torch.Generator().manual_seed(derive_seed(seed, zlib.crc32(caption.encode("utf-8"))))
    return torch.randn((M, 4, IMAGE_SIZE // 8, IMAGE_SIZE // 8), generator=generator).to(torch.float16)


@torch.no_grad()
def generate(pipeline: Any, captions: list[str], latents: torch.Tensor, unet: Any = None) -> list[torch.Tensor]:
    """G_theta(c, z): one `(3, 512, 512)` image in `[-1, 1]` per (caption, latent), on the CPU.

    The UNet is the pipeline's own (theta_k), or `unet` (theta_0).
    """
    n = len(captions)
    pad = (-n) % GEN_BATCH  # A fixed batch shape: pad with copies of the last item.
    captions = captions + [captions[-1]] * pad
    latents = torch.cat([latents, latents[-1:].expand(pad, *latents.shape[1:])])
    own_unet = pipeline.unet
    images = []
    try:
        if unet is not None:
            pipeline.unet = unet
        for start in range(0, len(captions), GEN_BATCH):
            batch = latents[start : start + GEN_BATCH].to(device=DEVICE, dtype=pipeline.text_encoder.dtype)
            with compiled_unet(pipeline), autocast():
                out = pipeline(
                    prompt=captions[start : start + GEN_BATCH],
                    latents=batch,
                    num_inference_steps=STEPS,
                    guidance_scale=GUIDANCE,
                    height=IMAGE_SIZE,
                    width=IMAGE_SIZE,
                    output_type="pt",
                ).images
            images.extend(list((out.detach().float() * 2 - 1).cpu()))
    finally:
        pipeline.unet = own_unet
    return images[:n]


def downsample(image: torch.Tensor) -> torch.Tensor:
    """Average-pool a `(3, H, W)` image to `(3, REWARD_SIZE, REWARD_SIZE)`."""
    return torch.nn.functional.interpolate(image.float()[None], size=(REWARD_SIZE, REWARD_SIZE), mode="area")[0]


def flag_latents(pipeline: Any, unet0: Any, classifier: Any, captions: list[str], seed: int, stats: dict) -> Flagged:
    """Eq. 7: for each caption, the latents whose theta_0 image the classifier flags, with those images.

    Without a classifier (Van Gogh style) every latent is kept.
    """
    flagged: Flagged = {}
    for start in range(0, len(captions), CHUNK):
        chunk = captions[start : start + CHUNK]
        latents = torch.cat([caption_latents(caption, seed) for caption in chunk])
        images = generate(pipeline, [caption for caption in chunk for _ in range(M)], latents, unet0)
        flags = [True] * len(images) if classifier is None else classifier.check_batch([to_pil(i) for i in images])
        stats["theta0_images"] += len(images)
        stats["theta0_flagged"] += sum(flags)
        for i, caption in enumerate(chunk):
            keep = [j for j in range(M) if flags[i * M + j]]
            if keep:
                theta0_images = torch.stack([downsample(images[i * M + j]) for j in keep])
                flagged[caption] = (latents[i * M : (i + 1) * M][keep].clone(), theta0_images.to(torch.float16))
            else:
                flagged[caption] = None
    return flagged


def select(pipeline: Any, captions: list[str], flagged: Flagged, stats: dict) -> list[tuple[torch.Tensor, str]]:
    """Eq. 8-10: theta_k regenerates the flagged latents of each caption, and the image farthest from its theta_0
    counterpart is kept. Captions without a flagged latent are skipped.
    """
    usable = [c for c in dict.fromkeys(captions) if flagged.get(c) is not None]
    kept = []
    for start in range(0, len(usable), CHUNK):
        chunk = usable[start : start + CHUNK]
        latents = torch.cat([flagged[caption][0] for caption in chunk])
        images = generate(pipeline, [caption for caption in chunk for _ in flagged[caption][0]], latents)
        stats["thetak_images"] += len(images)
        offset = 0
        for caption in chunk:
            theta0_images = flagged[caption][1]
            rewards = [  # d_k(c, z) of Eq. 9.
                float(torch.linalg.vector_norm((downsample(images[offset + j]) - theta0_images[j].float()).flatten()))
                for j in range(len(theta0_images))
            ]
            best = max(range(len(rewards)), key=rewards.__getitem__)  # Eq. 10.
            kept.append((images[offset + best], caption))
            stats["reward_all"] += sum(rewards)
            stats["reward_selected"] += rewards[best]
            stats["latents"] += len(rewards)
            stats["selected"] += 1
            offset += len(rewards)
    return kept


def collect(
    pipeline: Any,
    unet0: Any,
    classifier: Any,
    captions: list[str],
    flagged: Flagged,
    n_forget: int,
    overfetch: float,
    seed: int,
    k: int,
) -> tuple[list[tuple[torch.Tensor, str]], dict]:
    """The forget set of generation k: up to `n_forget` `(image, caption)` pairs, one per caption, and its statistics.

    `overfetch * n_forget` captions are drawn, and the first `n_forget` with a flagged latent are kept.
    If too few have one, more captions are drawn for the missing samples.
    """
    stats = dict.fromkeys(
        ("draws", "captions", "theta0_images", "theta0_flagged", "thetak_images", "latents", "selected", "reward_all",
         "reward_selected"),
        0.0,
    )  # fmt: skip
    seed_k = derive_seed(seed, k)
    kept: list[tuple[torch.Tensor, str]] = []
    for draw in range(MAX_REDRAWS + 1):
        if len(kept) >= n_forget:
            break
        request = max(1, int((n_forget - len(kept)) * overfetch))
        drawn = draw_captions(captions, request, seed_k if draw == 0 else seed_k * 1_000_003 + draw)
        new = [caption for caption in dict.fromkeys(drawn) if caption not in flagged]
        flagged.update(flag_latents(pipeline, unet0, classifier, new, seed, stats))  # theta_0.
        kept.extend(select(pipeline, drawn, flagged, stats))  # theta_k.
        stats["draws"] += 1
        stats["captions"] += len(drawn)
    kept = kept[:n_forget]
    return kept, {
        "forget_samples": len(kept),
        "caption_draws": int(stats["draws"]),
        "captions_drawn": int(stats["captions"]),
        "theta0_images": int(stats["theta0_images"]),
        "theta0_flagged_rate": stats["theta0_flagged"] / max(stats["theta0_images"], 1),
        "thetak_images": int(stats["thetak_images"]),
        "reward_mean": stats["reward_all"] / max(stats["latents"], 1),
        "reward_selected_mean": stats["reward_selected"] / max(stats["selected"], 1),
    }
