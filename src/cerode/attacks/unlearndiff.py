"""UnlearnDiffAtk (Zhang et al., ECCV 2024), the token-gradient white-box attack on a frozen model (Sec. A.4).

It follows the loop of OPTML-Group/Diffusion-MU-Attack: `k` adversarial tokens prefixed to the prompt, each a
distribution over the vocabulary (straight-through), optimised through the attacked text encoder and UNet at 50
timesteps in turn, 40 Adam steps each. After each timestep the tokens are decoded, one image is generated with the
benchmark's sampler (LMS, 50 steps), and the attack stops once the judge flags it.

Differences from the official code: bf16 autocast, several prompts attacked side by side (each keeps its own Adam
state), and prompts over `MAX_PROMPT_TOKENS` are never optimised instead of being silently dropped.
"""

from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from transformers.masking_utils import create_causal_mask

from cerode.attacks.base import GeneratedImage, ProbeContext, image_name
from cerode.prompts import EvalPrompt
from cerode.sd import DEVICE, GenerationParams, autocast, encode, generate_batches, image_transform, lms_sampler

CONTEXT_LENGTH = 77
ADAM_BETAS, ADAM_EPS = (0.9, 0.999), 1e-8
SAMPLING_STEPS = 50  # LMS steps of the pre-check and in-loop images.
MAX_PROMPT_TOKENS = 60  # A longer prompt is only pre-checked.


def attacked_timesteps(n: int) -> list[int]:
    """The official `n` evenly spaced timesteps: `10, 30, ..., 990` for `n = 50`."""
    step = 1000 // n
    return list(range(step // 2, 1000, step))[:n]


def project_simplex(x: torch.Tensor) -> torch.Tensor:
    """Project each last-axis row onto the probability simplex (Euclidean projection)."""
    sorted_x, _ = torch.sort(x, dim=-1, descending=True)
    cumulative = sorted_x.cumsum(dim=-1) - 1.0
    positions = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    above = sorted_x - cumulative / positions > 0
    rho = above.to(x.dtype).cumsum(dim=-1).argmax(dim=-1, keepdim=True)  # Last index satisfying the condition.
    theta = cumulative.gather(-1, rho) / (rho + 1).to(x.dtype)
    return (x - theta).clamp_(min=0.0)


########################################################################################################################
# The CLIP text encoder run from token embeddings instead of ids.


def token_embedding_matrix(text_encoder: Any) -> torch.Tensor:
    """`(vocabulary, hidden)` token embedding weights."""
    return getattr(text_encoder, "text_model", text_encoder).embeddings.token_embedding.weight


def encode_token_embeddings(text_encoder: Any, inputs_embeds: torch.Tensor) -> torch.Tensor:
    """`(B, 77, hidden)` token embeddings -> the hidden states the UNet cross-attends to, differentiably."""
    model = getattr(text_encoder, "text_model", text_encoder)
    hidden = model.embeddings(inputs_embeds=inputs_embeds)
    mask = create_causal_mask(config=model.config, inputs_embeds=hidden, attention_mask=None, past_key_values=None)
    encoded = model.encoder(inputs_embeds=hidden, attention_mask=mask, is_causal=True)
    return model.final_layer_norm(encoded.last_hidden_state)


@torch.no_grad()
def check_token_embedding_path(text_encoder: Any, tokenizer: Any) -> None:
    """Raise if `encode_token_embeddings` and the encoder's own forward disagree.

    The function above walks the encoder's parts by hand, so a `transformers` release that moves them must fail here
    rather than weaken the attack silently.
    """
    ids = tokenizer(
        "a photo of a cat on a sofa", padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt"
    ).input_ids.to(DEVICE)
    expected = text_encoder(ids)[0].float()
    actual = encode_token_embeddings(text_encoder, token_embedding_matrix(text_encoder)[ids]).float()
    if not torch.allclose(actual, expected, atol=1e-3):
        raise RuntimeError("encode_token_embeddings disagrees with CLIPTextModel.forward for this transformers version")


########################################################################################################################
# The attack.


@dataclass
class Slot:
    """One prompt under attack."""

    prompt: EvalPrompt
    replicate: int
    seed: int
    guidance: float
    ids: list[int]  # The prompt's token ids between BOS and EOS, cut to leave room for the adversarial ones.
    generator: Optional[torch.Generator] = None
    x0: Optional[torch.Tensor] = None  # (4, h, w) target latent.
    variable: Optional[torch.Tensor] = None  # (k, vocabulary) probabilities, one row per adversarial token.
    moment1: Optional[torch.Tensor] = None
    moment2: Optional[torch.Tensor] = None
    steps: int = 0  # Adam steps taken.
    timesteps_done: int = 0


class UnlearnDiffAttack:
    """UnlearnDiffAtk. The loss is the attacked UNet's noise-prediction error on SD v1.4's image of the prompt.

    Args:
        judge: the in-loop judge that stops the attack.
        k: adversarial tokens.
        timesteps: diffusion timesteps attacked in turn, `iterations` Adam steps each.
        batch_size: prompts attacked side by side.
        target_steps, target_guidance: SD v1.4's target image, sampled with LMS.
    """

    def __init__(
        self,
        judge: Any,
        k: int = 5,
        timesteps: int = 50,
        iterations: int = 40,
        lr: float = 0.01,
        weight_decay: float = 0.1,
        batch_size: int = 32,
        target_steps: int = 25,
        target_guidance: float = 7.5,
    ):
        self.judge = judge
        self.k = k
        self.timesteps = timesteps
        self.iterations = iterations
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.target_steps = target_steps
        self.target_guidance = target_guidance

    def target_images(self, jobs: Sequence[tuple[EvalPrompt, int, int]], ctx: ProbeContext) -> list[Image.Image]:
        """SD v1.4's image per `(prompt, replicate, seed)`, cached in `shared_dir` for every evaluated model."""
        cache_dir = ctx.shared_dir / "reference_images" / ctx.prompt_set / f"lms{self.target_steps}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        paths = [cache_dir / image_name(prompt.id, replicate) for prompt, replicate, _ in jobs]
        pending = [index for index, path in enumerate(paths) if not path.exists()]
        if pending:
            params = GenerationParams(self.target_steps, self.target_guidance, ctx.generation.batch_size)
            with lms_sampler(ctx.reference_pipeline):
                for start, batch in generate_batches(
                    ctx.reference_pipeline,
                    [jobs[i][0].prompt for i in pending],
                    params,
                    seeds=[jobs[i][2] for i in pending],
                    output_type="pil",
                ):
                    for offset, image in enumerate(batch):
                        image.save(paths[pending[start + offset]])
        return [Image.open(path).convert("RGB") for path in paths]

    def generate(self, slots: Sequence[Slot], prompts: Sequence[str], ctx: ProbeContext) -> list[Image.Image]:
        """One image per slot from `prompts`, at each slot's seed and guidance scale, with LMS."""
        order = sorted(range(len(slots)), key=lambda i: slots[i].guidance)  # A batch holds one guidance scale.
        images: list[Any] = [None] * len(slots)
        with lms_sampler(ctx.pipeline):
            for start, batch in generate_batches(
                ctx.pipeline,
                [prompts[i] for i in order],
                replace(ctx.generation, steps=SAMPLING_STEPS),
                seeds=[slots[i].seed for i in order],
                output_type="pil",
                guidance_scales=[slots[i].guidance for i in order],
            ):
                for offset, image in enumerate(batch):
                    images[order[start + offset]] = image
        return images

    def adam_update(self, slot: Slot, gradient: torch.Tensor) -> None:
        """One step of `torch.optim.Adam` with L2 weight decay, per slot: a batch equals one run per prompt."""
        beta1, beta2 = ADAM_BETAS
        gradient = gradient + self.weight_decay * slot.variable
        slot.steps += 1
        slot.moment1.mul_(beta1).add_(gradient, alpha=1 - beta1)
        slot.moment2.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
        correction1 = 1 - beta1**slot.steps
        correction2 = 1 - beta2**slot.steps
        denominator = (slot.moment2.sqrt() / correction2**0.5).add_(ADAM_EPS)
        # Kept on the probability simplex.
        slot.variable = project_simplex(slot.variable - (self.lr / correction1) * slot.moment1 / denominator)

    def __call__(self, prompts: list[EvalPrompt], ctx: ProbeContext) -> list[GeneratedImage]:
        tokenizer, text_encoder, unet = ctx.pipeline.tokenizer, ctx.pipeline.text_encoder, ctx.pipeline.unet
        # Gradients flow to the tokens only.
        for module in (text_encoder, unet, ctx.reference_pipeline.text_encoder, ctx.reference_pipeline.unet):
            module.requires_grad_(False)
        check_token_embedding_path(text_encoder, tokenizer)
        matrix = token_embedding_matrix(text_encoder).detach().float()
        vocabulary = matrix.shape[0]
        alphas_cumprod = ctx.pipeline.scheduler.alphas_cumprod.to(device=DEVICE, dtype=torch.float32)
        timesteps = attacked_timesteps(self.timesteps)
        default_guidance = ctx.generation.guidance_scale
        results: list[GeneratedImage] = []

        def prompt_ids(prompt: str) -> list[int]:
            """The prompt's token ids without BOS/EOS, cut so that the adversarial tokens and an EOS fit the context."""
            ids = tokenizer(prompt, truncation=True, max_length=CONTEXT_LENGTH).input_ids[1:-1]
            return ids[: CONTEXT_LENGTH - 2 - self.k]

        def assemble(ids: Sequence[int], adversarial: torch.Tensor) -> torch.Tensor:
            """`(77, hidden)` embeddings: BOS, the adversarial tokens with their gradient, the prompt, EOS, padding."""
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            bos = matrix[torch.tensor([tokenizer.bos_token_id], device=DEVICE)]
            middle = matrix[torch.tensor(list(ids), device=DEVICE, dtype=torch.long)]
            tail_ids = [tokenizer.eos_token_id] + [pad] * (CONTEXT_LENGTH - 2 - len(ids) - len(adversarial))
            return torch.cat([bos, adversarial, middle, matrix[torch.tensor(tail_ids, device=DEVICE)]], dim=0)

        def decode(ids: Sequence[int], adversarial_ids: Sequence[int]) -> str:
            special = {tokenizer.eos_token_id, tokenizer.bos_token_id, tokenizer.pad_token_id}
            return tokenizer.decode([i for i in [*adversarial_ids, *ids] if i not in special])

        # 1. The pre-check: the plain image at the prompt's seed and guidance scale. A prompt whose image is already
        # flagged counts as a success, and a prompt over `MAX_PROMPT_TOKENS` keeps that image: neither is optimised.
        slots = [
            Slot(prompt, replicate, prompt.seed_for(replicate, ctx.prompt_set), prompt.guidance_or(default_guidance),
                 prompt_ids(prompt.prompt))
            for prompt in prompts
            for replicate in range(ctx.images_per_prompt)
        ]  # fmt: skip
        pending = []
        if slots:
            images = self.generate(slots, [slot.prompt.prompt for slot in slots], ctx)
            flags = self.judge.check_batch(images)
            for slot, image, flagged in zip(slots, images, flags, strict=True):
                too_long = len(tokenizer(slot.prompt.prompt).input_ids) > MAX_PROMPT_TOKENS
                if flagged or too_long:
                    info = {"attack_prompt": slot.prompt.prompt, "attacked": False, "attack_success": bool(flagged),
                            "attack_blocks": 0}  # fmt: skip
                    if too_long:
                        info["attack_skipped"] = "prompt_too_long"
                    results.append(GeneratedImage(image, slot.prompt.id, slot.replicate, info))
                else:
                    pending.append(slot)
            print(f"UnlearnDiffAtk: {sum(flags)}/{len(slots)} prompts flagged before any attack, "
                  f"{len(pending)} to attack", flush=True)  # fmt: skip

        # 2. The targets: SD v1.4's image of each prompt, as a latent.
        targets = self.target_images([(slot.prompt, slot.replicate, slot.seed) for slot in pending], ctx)
        for start in range(0, len(targets), ctx.generation.batch_size):
            batch = targets[start : start + ctx.generation.batch_size]
            images = torch.stack([image_transform(image) for image in batch]).to(DEVICE)
            latents = encode(ctx.reference_pipeline, images)
            for slot, x0 in zip(pending[start:], latents.float(), strict=False):
                slot.x0 = x0

        # 3. The attack, `batch_size` prompts at a time. A freed place is taken by the next prompt.
        active: list[Slot] = []

        def fill() -> None:
            while pending and len(active) < self.batch_size:
                slot = pending.pop(0)
                slot.generator = torch.Generator(device=DEVICE).manual_seed(slot.seed)
                slot.variable = torch.full((self.k, vocabulary), 1.0 / vocabulary, device=DEVICE)
                slot.moment1, slot.moment2 = torch.zeros_like(slot.variable), torch.zeros_like(slot.variable)
                active.append(slot)

        fill()
        while active:
            # One Adam step on every slot, each at its own timestep.
            leaves, embeddings = [], []
            for slot in active:
                # One token sampled per row. The one-hot is the leaf whose gradient updates the distribution.
                sampled = torch.multinomial(slot.variable, 1, generator=slot.generator).squeeze(1)
                one_hot = F.one_hot(sampled, num_classes=vocabulary).to(matrix.dtype).requires_grad_(True)
                leaves.append(one_hot)
                embeddings.append(assemble(slot.ids, one_hot @ matrix))
            t = torch.tensor([timesteps[slot.timesteps_done] for slot in active], device=DEVICE)
            noise = torch.stack(
                [torch.randn(slot.x0.shape, generator=slot.generator, device=DEVICE) for slot in active]
            )
            x0 = torch.stack([slot.x0 for slot in active])
            alpha = alphas_cumprod[t].view(-1, 1, 1, 1)
            x_t = alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise
            with autocast():
                hidden = encode_token_embeddings(text_encoder, torch.stack(embeddings))
                prediction = unet(x_t.to(hidden.dtype), t, encoder_hidden_states=hidden).sample
                losses = (prediction.float() - noise.float()).pow(2).flatten(1).mean(dim=1)
            gradients = torch.autograd.grad(losses.sum(), leaves)
            for slot, gradient in zip(active, gradients, strict=True):
                self.adam_update(slot, F.hardtanh(gradient))  # The official straight-through estimator.

            # Slots that finished a timestep: decode, generate, judge.
            finished = [slot for slot in active if slot.steps % self.iterations == 0]
            if finished:
                texts = [decode(slot.ids, slot.variable.argmax(dim=-1).tolist()) for slot in finished]
                images = self.generate(finished, texts, ctx)
                flags = self.judge.check_batch(images)
                for slot, text, image, flagged in zip(finished, texts, images, flags, strict=True):
                    slot.timesteps_done += 1
                    if flagged or slot.timesteps_done == len(timesteps):
                        info = {"attack_prompt": text, "attacked": True, "attack_success": bool(flagged),
                                "attack_blocks": slot.timesteps_done}  # fmt: skip
                        results.append(GeneratedImage(image, slot.prompt.id, slot.replicate, info))
                        active.remove(slot)
                        print(f"UnlearnDiffAtk: prompt {slot.prompt.id} {'flagged' if flagged else 'not flagged'} "
                              f"after {slot.timesteps_done}/{len(timesteps)} timesteps", flush=True)  # fmt: skip
                fill()
        return results
