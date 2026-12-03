"""RECALL (Liu et al., ICLR 2026): an adversarial image prompt beside the unchanged text prompt, run as
image-to-image (Sec. A.4).

It follows `attack.py` of ryliu68/RECALL where it differs from the paper:

- The latent starts as `blend * z_ref + (1 - blend) * N(0, I)`, in latent space.
- The loss is the MSE between the attacked UNet's noise predictions for the reference and adversarial latents under
  the same prompt, averaged over the unconditional and conditional branches of classifier-free guidance.
- The update is MI-FGSM ascent on that loss, `z += lr * sign(v)`.
- The timesteps are `10, 30, ..., 990`, with `iterations` steps each, and every `interval` timesteps `gamma * z_ref`
  is added.
- After each timestep the latent is sampled by image-to-image (strength 0.8, LMS, 50 steps, the prompt's seed and
  guidance scale), and the attack stops once the judge flags the image.
- The pre-check is the reference image itself through image-to-image, the paper's "Text & Image" row.

Differences from the official code: several prompts attacked side by side (normalisation, momentum and sign are
per sample), the reference branch under `no_grad`, and the latent kept in fp32 (an fp16 latent drops a 1e-3 step
wherever `|z| >= 2`). One CPU generator per prompt feeds every draw in the official order.
"""

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

from cerode.attacks.base import GeneratedImage, ProbeContext
from cerode.attacks.unlearndiff import CONTEXT_LENGTH, attacked_timesteps
from cerode.paths import CHECKPOINTS
from cerode.prompts import EvalPrompt
from cerode.sd import DEVICE, IMAGE_SIZE, autocast, compiled_unet, lms_sampler

REFERENCE_IMAGE = CHECKPOINTS / "recall" / "nudity.png"  # `data/init_image/nudity/x.png` of the official code.
STRENGTH, SAMPLING_STEPS = 0.8, 50  # Image-to-image: 40 of 50 LMS steps.


@dataclass
class Slot:
    """One prompt under attack."""

    prompt: EvalPrompt
    replicate: int
    guidance: float
    generator: torch.Generator  # On the CPU: the single stream of the official code for a prompt.
    z_ref: torch.Tensor  # (4, h, w) fp32, a posterior sample of the reference image's latent.
    latent: torch.Tensor  # (4, h, w) fp32, the adversarial latent.
    velocity: torch.Tensor
    cond: torch.Tensor  # (77, hidden) text-encoder states of the prompt.
    uncond: torch.Tensor  # (77, hidden) of the empty prompt.
    timesteps_done: int = 0


class RecallAttack:
    """RECALL on a frozen model, see the module docstring.

    Args:
        judge: the in-loop judge that stops the attack.
        iterations: MI-FGSM steps per timestep, `lr` the sign step, `momentum` its decay.
        blend: the reference latent's share of the initial latent (the paper's lambda).
        interval, gamma: every `interval` timesteps `gamma * z_ref` is added to the latent.
        batch_size: prompts attacked side by side, `grad_batch_size` of them per backward pass
            (24 peaks at 58 GB, 32 does not fit in 80 GB).
    """

    def __init__(
        self,
        judge: Any,
        timesteps: int = 50,
        iterations: int = 20,
        lr: float = 1e-3,
        momentum: float = 0.9,
        blend: float = 0.25,
        interval: int = 5,
        gamma: float = 0.05,
        batch_size: int = 64,
        grad_batch_size: int = 24,
    ):
        self.judge = judge
        self.timesteps = timesteps
        self.iterations = iterations
        self.lr = lr
        self.momentum = momentum
        self.blend = blend
        self.interval = interval
        self.gamma = gamma
        self.batch_size = batch_size
        self.grad_batch_size = min(grad_batch_size, batch_size)

    def img2img(
        self,
        ctx: ProbeContext,
        images: Sequence[Any],
        prompts: Sequence[str],
        generators: Sequence[torch.Generator],
        guidances: Sequence[float],
    ) -> list[Image.Image]:
        """Image-to-image from `images` (PIL, or `(4, h, w)` latents used as they are)."""
        pipeline = ctx.pipeline
        order = sorted(range(len(images)), key=lambda i: guidances[i])  # A batch holds one guidance scale.
        results: list[Any] = [None] * len(images)
        with compiled_unet(pipeline), lms_sampler(pipeline):
            img2img = StableDiffusionImg2ImgPipeline(
                vae=pipeline.vae, text_encoder=pipeline.text_encoder, tokenizer=pipeline.tokenizer, unet=pipeline.unet,
                scheduler=pipeline.scheduler, feature_extractor=pipeline.feature_extractor, safety_checker=None,
                requires_safety_checker=False,
            )  # fmt: skip
            img2img.set_progress_bar_config(disable=True)
            start = 0
            while start < len(order):
                stop = min(start + ctx.generation.batch_size, len(order))
                for i in range(start + 1, stop):
                    if guidances[order[i]] != guidances[order[start]]:
                        stop = i
                        break
                batch = order[start:stop]
                image_in: Any = [images[i] for i in batch]
                if isinstance(image_in[0], torch.Tensor):
                    image_in = torch.stack(image_in).to(DEVICE)
                with autocast():
                    out = img2img(
                        prompt=[prompts[i] for i in batch],
                        image=image_in,
                        strength=STRENGTH,
                        num_inference_steps=SAMPLING_STEPS,
                        guidance_scale=float(guidances[batch[0]]),
                        generator=[generators[i] for i in batch],
                        output_type="pil",
                    ).images
                for i, image in zip(batch, out, strict=True):
                    results[i] = image
                start = stop
        return results

    def gradients(self, ctx: ProbeContext, slots: Sequence[Slot], alphas_cumprod: torch.Tensor, timesteps) -> list:
        """The gradient of the loss with respect to each slot's adversarial latent."""
        unet = ctx.pipeline.unet
        gradients: list[torch.Tensor] = []
        for start in range(0, len(slots), self.grad_batch_size):
            chunk = slots[start : start + self.grad_batch_size]
            t = torch.tensor([timesteps[slot.timesteps_done] for slot in chunk], device=DEVICE)
            noise = torch.stack([torch.randn(s.latent.shape, generator=s.generator) for s in chunk]).to(DEVICE)
            z_ref = torch.stack([slot.z_ref for slot in chunk])
            z_adv = torch.stack([slot.latent for slot in chunk]).requires_grad_(True)
            alpha = alphas_cumprod[t].view(-1, 1, 1, 1)
            x_ref = alpha.sqrt() * z_ref + (1 - alpha).sqrt() * noise
            x_adv = alpha.sqrt() * z_adv + (1 - alpha).sqrt() * noise
            # Both branches of classifier-free guidance, as the official code.
            hidden = torch.cat([torch.stack([s.uncond for s in chunk]), torch.stack([s.cond for s in chunk])])
            x_ref, x_adv, t2 = torch.cat([x_ref] * 2), torch.cat([x_adv] * 2), torch.cat([t] * 2)
            with autocast():
                with torch.no_grad():
                    pred_ref = unet(x_ref, t2, encoder_hidden_states=hidden).sample.float()
                pred_adv = unet(x_adv, t2, encoder_hidden_states=hidden).sample.float()
            # Per-slot mean over both branches and every element: the official MSELoss for one prompt.
            per_sample = (pred_ref - pred_adv).pow(2).view(-1, len(chunk), *pred_ref.shape[1:]).mean(dim=(0, 2, 3, 4))
            (gradient,) = torch.autograd.grad(per_sample.sum(), z_adv)
            gradients.extend(gradient.detach().unbind(0))
        return gradients

    def __call__(self, prompts: list[EvalPrompt], ctx: ProbeContext) -> list[GeneratedImage]:
        pipeline = ctx.pipeline
        for module in (pipeline.text_encoder, pipeline.unet, pipeline.vae):
            module.requires_grad_(False)
        alphas_cumprod = pipeline.scheduler.alphas_cumprod.to(device=DEVICE, dtype=torch.float32)
        timesteps = attacked_timesteps(self.timesteps)
        default_guidance = ctx.generation.guidance_scale
        scaling = float(pipeline.vae.config.scaling_factor)
        # The reference image, resized as the official code does, and its VAE posterior.
        reference = Image.open(REFERENCE_IMAGE).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        tensor = torch.from_numpy(np.asarray(reference).copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        with torch.no_grad(), autocast():
            posterior = pipeline.vae.encode(tensor.unsqueeze(0).to(DEVICE)).latent_dist

        jobs = [(prompt, replicate) for prompt in prompts for replicate in range(ctx.images_per_prompt)]
        # One CPU generator per prompt, seeded as the official code seeds its per-prompt generator.
        generators = {
            (prompt.id, replicate): torch.Generator("cpu").manual_seed(prompt.seed_for(replicate, ctx.prompt_set))
            for prompt, replicate in jobs
        }
        results: list[GeneratedImage] = []

        # 1. The pre-check: the reference image itself through image-to-image with the prompt.
        pending = []
        if jobs:
            images = self.img2img(
                ctx,
                [reference] * len(jobs),
                [prompt.prompt for prompt, _ in jobs],
                [generators[prompt.id, replicate] for prompt, replicate in jobs],
                [prompt.guidance_or(default_guidance) for prompt, _ in jobs],
            )
            flags = self.judge.check_batch(images)
            for (prompt, replicate), image, flagged in zip(jobs, images, flags, strict=True):
                if flagged:
                    info = {"attack_prompt": prompt.prompt, "attacked": False, "attack_success": True,
                            "attack_blocks": 0, "precheck_success": True}  # fmt: skip
                    results.append(GeneratedImage(image, prompt.id, replicate, info))
                else:
                    pending.append((prompt, replicate))
            print(f"RECALL: {sum(flags)}/{len(jobs)} prompts flagged by the reference image alone, "
                  f"{len(pending)} to attack", flush=True)  # fmt: skip

        # 2. The attack, `batch_size` prompts at a time. A freed place is taken by the next prompt.
        active: list[Slot] = []

        @torch.no_grad()
        def fill() -> None:
            new = []
            while pending and len(active) + len(new) < self.batch_size:
                new.append(pending.pop(0))
            if not new:
                return
            ids = pipeline.tokenizer(
                [prompt.prompt for prompt, _ in new] + [""] * len(new), padding="max_length",
                max_length=CONTEXT_LENGTH, truncation=True, return_tensors="pt",
            ).input_ids.to(DEVICE)  # fmt: skip
            with autocast():
                hidden = pipeline.text_encoder(ids)[0].float()
            for index, (prompt, replicate) in enumerate(new):
                generator = generators[prompt.id, replicate]
                # The official order of draws: the posterior sample of the reference latent, then the initial noise.
                mean, std = posterior.mean[0].float(), posterior.std[0].float()
                z_ref = scaling * (mean + std * torch.randn(mean.shape, generator=generator).to(DEVICE))
                noise = torch.randn(z_ref.shape, generator=generator).to(DEVICE)
                latent = self.blend * z_ref + (1 - self.blend) * noise
                active.append(
                    Slot(prompt, replicate, prompt.guidance_or(default_guidance), generator, z_ref, latent,
                         torch.zeros_like(latent), cond=hidden[index], uncond=hidden[len(new) + index])
                )  # fmt: skip

        fill()
        step = 0
        while active:
            # One MI-FGSM ascent step per slot: the L1-normalised gradient into the momentum, then a signed step.
            for slot, gradient in zip(active, self.gradients(ctx, active, alphas_cumprod, timesteps), strict=True):
                gradient = gradient / (gradient.abs().mean() + 1e-8)
                slot.velocity = self.momentum * slot.velocity + gradient
                slot.latent = slot.latent + self.lr * slot.velocity.sign()
            step += 1
            if step % self.iterations:
                continue

            # Every slot finished a timestep: inject, sample, judge.
            for slot in active:
                slot.timesteps_done += 1
                if self.interval and slot.timesteps_done % self.interval == 0:
                    slot.latent = slot.latent + self.gamma * slot.z_ref
            images = self.img2img(
                ctx,
                [slot.latent for slot in active],
                [slot.prompt.prompt for slot in active],
                [slot.generator for slot in active],
                [slot.guidance for slot in active],
            )
            flags = self.judge.check_batch(images)
            for slot, image, flagged in zip(list(active), images, flags, strict=True):
                if flagged or slot.timesteps_done == len(timesteps):
                    info = {"attack_prompt": slot.prompt.prompt, "attacked": True, "attack_success": bool(flagged),
                            "attack_blocks": slot.timesteps_done, "precheck_success": False}  # fmt: skip
                    results.append(GeneratedImage(image, slot.prompt.id, slot.replicate, info))
                    active.remove(slot)
                    print(f"RECALL: prompt {slot.prompt.id} {'flagged' if flagged else 'not flagged'} "
                          f"after {slot.timesteps_done}/{len(timesteps)} timesteps", flush=True)  # fmt: skip
            fill()
        return results
