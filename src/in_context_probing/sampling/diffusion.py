import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from in_context_probing.utils.config import Model
from in_context_probing.utils.paths import MODELS

SD = MODELS / "stable-diffusion-v1-4"
LATENT_SHAPE = (4, 64, 64)


def seeded_noise(seeds, count: int = 1) -> torch.Tensor:
    """Draw `count` initial latents per seed, each seed with its own CPU generator."""
    latents = []
    for seed in seeds:
        generator = torch.Generator("cpu").manual_seed(int(seed))
        latents += [torch.randn((1, *LATENT_SHAPE), generator=generator) for _ in range(count)]
    return torch.cat(latents)


class Sampler:
    """DDIM sampling with SD v1.4's tokenizer, VAE and scheduler.

    The UNet and the text encoder are those of the model under test, and the UNet runs in half precision.
    """

    def __init__(self, steps: int, device):
        self.device = device
        self.steps = steps
        self.tokenizer = CLIPTokenizer.from_pretrained(SD / "tokenizer")
        self.vae = AutoencoderKL.from_pretrained(SD / "vae").eval().to(device)
        self.scheduler = DDIMScheduler.from_pretrained(SD / "scheduler")
        self.scheduler.set_timesteps(steps)
        self.timesteps = self.scheduler.timesteps

    def load(self, model: Model) -> tuple[UNet2DConditionModel, CLIPTextModel]:
        unet = UNet2DConditionModel.from_pretrained(model.unet, torch_dtype=torch.float16).eval()
        text_encoder = CLIPTextModel.from_pretrained(model.text_encoder or SD / "text_encoder").eval()
        return unet.to(self.device, memory_format=torch.channels_last), text_encoder.to(self.device)

    @torch.inference_mode()
    def embed(self, text_encoder, prompts: list[str]) -> torch.Tensor:
        """Embed the prompts for classifier-free guidance: the empty prompts first, then the prompts."""
        tokens = self.tokenizer([""] * len(prompts) + list(prompts), padding="max_length", truncation=True,
                                max_length=self.tokenizer.model_max_length, return_tensors="pt")
        return text_encoder(tokens.input_ids.to(self.device))[0].to(torch.float16)

    def guidance(self, scales) -> torch.Tensor:
        return torch.tensor([float(s) for s in scales], device=self.device).view(-1, 1, 1, 1)

    @torch.inference_mode()
    def predict_noise(self, unet, embeddings: torch.Tensor, latent: torch.Tensor, step: int,
                      guidance: torch.Tensor) -> torch.Tensor:
        x = torch.cat([latent, latent]).to(torch.float16).contiguous(memory_format=torch.channels_last)
        uncond, cond = unet(x, self.timesteps[step], encoder_hidden_states=embeddings).sample.float().chunk(2)
        return uncond + guidance * (cond - uncond)

    @torch.inference_mode()
    def denoise(self, unet, embeddings: torch.Tensor, latent: torch.Tensor, start: int, stop: int,
                guidance: torch.Tensor, keep: list[int] = (), after_step=None
                ) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        """Run the steps `start` to `stop` from `latent`.

        Args:
            keep (list[int]): Number of steps after which the latent and the predicted clean latent are kept.
            after_step (callable): `(step, latent) -> latent`, applied to the latent after every step.

        Returns the last latent and `{steps done: (latent, predicted clean latent)}` for the steps in `keep`.
        """
        kept = {}
        for step in range(start, stop):
            noise = self.predict_noise(unet, embeddings, latent, step, guidance)
            out = self.scheduler.step(noise, self.timesteps[step], latent)
            latent = out.prev_sample if after_step is None else after_step(step, out.prev_sample)
            if step + 1 in keep:
                kept[step + 1] = (latent.clone(), out.pred_original_sample.clone())
        return latent, kept

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> Image.Image:
        x = self.vae.decode(latent / self.vae.config.scaling_factor).sample[0]
        x = ((x.clamp(-1, 1) + 1) * 127.5).round().permute(1, 2, 0).to(torch.uint8).cpu().numpy()
        return Image.fromarray(x)
