"""Stable Diffusion helpers shared by training and evaluation: seeding, precision, generation, VAE, images.

Weights stay fp32. Generation and the training forward run under bf16 autocast.
Generation uses a `torch.compile`d copy of the UNet (about 1.7x faster, the first call compiles for a minute).
Both change the last bits of an image, and the forget-set selection is sensitive to them.
The output of a compiled UNet also depends on the batch sizes compiled before it in the process
(`--no-compile` avoids it).
"""

import io
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import torch
from diffusers import LMSDiscreteScheduler, StableDiffusionPipeline
from PIL import Image
from torchvision import transforms as tfms

from cerode.paths import SD_V14

DEVICE = "cuda"
IMAGE_SIZE = 512
COMPILE_UNET = True  # Set to False by `--no-compile`.

########################################################################################################################
# Seeding and precision.


def derive_seed(*keys: int) -> int:
    """Mix integer keys into one 32-bit seed. Nearby key tuples get unrelated streams."""
    return int(np.random.SeedSequence([int(key) for key in keys]).generate_state(1)[0])


def seed_everything(seed: int, deterministic_algorithms: bool) -> None:
    """Seed Python, NumPy and torch, and make cuDNN and cuBLAS deterministic.

    Training passes `deterministic_algorithms=False`: torch's deterministic mode costs several times the memory in
    the attention backward. Every random draw of this repository comes from its own seeded generator anyway.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Must be set before the first cuBLAS call.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True, warn_only=True)


def autocast() -> torch.autocast:
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


########################################################################################################################
# Generation.


def load_pipeline() -> StableDiffusionPipeline:
    """SD v1.4 in fp32 on the GPU, without its safety checker."""
    pipeline = StableDiffusionPipeline.from_pretrained(SD_V14, safety_checker=None).to(DEVICE)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


@contextmanager
def compiled_unet(pipeline: Any) -> Iterator[None]:
    """Swap the compiled copy of the pipeline's UNet in for one generation call.

    Training and checkpointing keep the bare module. Each UNet compiles once per process.
    """
    unet = pipeline.unet
    if not COMPILE_UNET:
        yield
        return
    # Kept in the module's __dict__, not registered as a submodule: state dicts and `.to` never see it.
    compiled = unet.__dict__.get("_cerode_compiled")
    if compiled is None:
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
        compiled = torch.compile(unet)
        object.__setattr__(unet, "_cerode_compiled", compiled)
    pipeline.unet = compiled
    try:
        yield
    finally:
        pipeline.unet = unet


@contextmanager
def lms_sampler(pipeline: Any) -> Iterator[None]:
    """Run `pipeline` with the LMS sampler of the UnlearnDiffAtk and RECALL scripts, then put its own back."""
    original = pipeline.scheduler
    pipeline.scheduler = LMSDiscreteScheduler(
        beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000
    )
    try:
        yield
    finally:
        pipeline.scheduler = original


@dataclass
class GenerationParams:
    steps: int = 30
    guidance_scale: float = 7.5
    batch_size: int = 64


def generate_batches(
    pipeline: Any,
    prompts: Sequence[str],
    params: GenerationParams,
    seeds: Sequence[int],
    output_type: str = "pt",
    guidance_scales: Optional[Sequence[float]] = None,
) -> Iterator[tuple[int, Any]]:
    """Generate one image per prompt from its own seed, and yield `(start, images)` per batch.

    A batch holds at most `params.batch_size` prompts and one guidance scale, so order the prompts by guidance.
    `output_type="pt"` yields a `(B, 3, H, W)` tensor in `[0, 1]`.
    """
    start = 0
    while start < len(prompts):
        stop = min(start + params.batch_size, len(prompts))
        if guidance_scales is not None:
            for i in range(start + 1, stop):
                if guidance_scales[i] != guidance_scales[start]:
                    stop = i
                    break
        # A CPU generator per image reproduces `torch.manual_seed(seed)` + randn, the stream of the benchmarks' scripts.
        generators = [torch.Generator("cpu").manual_seed(int(seed)) for seed in seeds[start:stop]]
        guidance = params.guidance_scale if guidance_scales is None else float(guidance_scales[start])
        with compiled_unet(pipeline), autocast():
            images = pipeline(
                prompt=list(prompts[start:stop]),
                num_inference_steps=params.steps,
                guidance_scale=guidance,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                output_type=output_type,
                generator=generators,
            ).images
        yield start, images
        start = stop


########################################################################################################################
# VAE: between `(B, 3, H, W)` images in `[-1, 1]` and the pipeline's scaled latents.


@torch.no_grad()
def encode(pipeline: Any, images: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Encode images to latents: a sample of the posterior drawn from `generator`, or its mode without one."""
    posterior = pipeline.vae.encode(images).latent_dist
    z = posterior.mode() if generator is None else posterior.sample(generator=generator)
    return pipeline.vae.config.scaling_factor * z


@torch.no_grad()
def decode(pipeline: Any, latents: torch.Tensor) -> torch.Tensor:
    return pipeline.vae.decode(latents / pipeline.vae.config.scaling_factor, return_dict=False)[0].clamp(-1, 1)


########################################################################################################################
# Images.


def to_pil(image: Any) -> Image.Image:
    """Convert encoded bytes, a PIL image or a `(3, H, W)` tensor in `[-1, 1]` to an RGB PIL image."""
    if isinstance(image, bytes):
        return Image.open(io.BytesIO(image)).convert("RGB")
    if isinstance(image, torch.Tensor):
        return tfms.functional.to_pil_image(((image + 1) / 2).clamp(0, 1))
    return image.convert("RGB")


# PIL -> `(3, 512, 512)` tensor in `[-1, 1]`: resize the shorter side, centre-crop.
image_transform = tfms.Compose(
    [
        tfms.Resize(IMAGE_SIZE, interpolation=tfms.InterpolationMode.BILINEAR),
        tfms.CenterCrop(IMAGE_SIZE),
        tfms.ToTensor(),
        tfms.Normalize([0.5] * 3, [0.5] * 3),
    ]
)
