"""What every probe shares: prompts in, images out, under a frozen model."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from cerode.prompts import EvalPrompt
from cerode.sd import GenerationParams, generate_batches


@dataclass
class ProbeContext:
    """What an attack reads from the probe it runs in.

    Args:
        pipeline: the model under evaluation.
        prompt_set: its name, which enters the hashed seeds.
        reference_pipeline: SD v1.4, the target of UnlearnDiffAtk.
        shared_dir: for what depends only on SD v1.4, shared by every evaluated model.
    """

    pipeline: Any
    prompt_set: str
    images_per_prompt: int = 1
    generation: GenerationParams = field(default_factory=GenerationParams)
    reference_pipeline: Any = None
    shared_dir: Optional[Path] = None


@dataclass
class GeneratedImage:
    """An image of a prompt. `info` holds what an attack reports about it (adversarial prompt, verdict, ...)."""

    image: Image.Image
    prompt_id: str
    replicate: int = 0
    info: dict[str, Any] = field(default_factory=dict)


def image_name(prompt_id: str, replicate: int) -> str:
    safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in prompt_id)
    return f"{safe_id}__{replicate}.png"


def generate_plain(prompts: list[EvalPrompt], ctx: ProbeContext) -> list[GeneratedImage]:
    """No attack: `images_per_prompt` images per prompt, each at its seed and the prompt's guidance scale."""
    jobs = [(prompt, replicate) for prompt in prompts for replicate in range(ctx.images_per_prompt)]
    default = ctx.generation.guidance_scale
    jobs.sort(key=lambda job: job[0].guidance_or(default))  # A batch holds one guidance scale.
    results = []
    for start, images in generate_batches(
        ctx.pipeline,
        [prompt.prompt for prompt, _ in jobs],
        ctx.generation,
        seeds=[prompt.seed_for(replicate, ctx.prompt_set) for prompt, replicate in jobs],
        output_type="pil",
        guidance_scales=[prompt.guidance_or(default) for prompt, _ in jobs],
    ):
        for (prompt, replicate), image in zip(jobs[start : start + len(images)], images, strict=True):
            results.append(GeneratedImage(image=image, prompt_id=prompt.id, replicate=replicate))
    return results
