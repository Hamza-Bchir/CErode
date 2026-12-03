import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from linear_probing.utils import MODELS, Model

SD = MODELS / "stable-diffusion-v1-4"
LATENT_SHAPE = (4, 64, 64)


def load_vae(device) -> AutoencoderKL:
    return AutoencoderKL.from_pretrained(SD / "vae", torch_dtype=torch.float32).to(device).eval()


def load_unet(model: Model, device) -> UNet2DConditionModel:
    return UNet2DConditionModel.from_pretrained(model.unet, torch_dtype=torch.float32).to(device).eval()


def load_text_encoder(model: Model, device) -> tuple[CLIPTokenizer, CLIPTextModel]:
    """Load SD's tokenizer, with the model's own text encoder if it has one and SD's otherwise."""
    tokenizer = CLIPTokenizer.from_pretrained(SD / "tokenizer")
    folder = model.text_encoder or SD / "text_encoder"
    return tokenizer, CLIPTextModel.from_pretrained(folder, torch_dtype=torch.float32).to(device).eval()


@torch.no_grad()
def encode_prompts(tokenizer, encoder, prompts: list[str], device, batch_size: int = 256) -> torch.Tensor:
    """Return the `(len(prompts), 77, 768)` CLIP hidden states on the CPU: what the UNet's cross-attention reads."""
    out = []
    for start in range(0, len(prompts), batch_size):
        tokens = tokenizer(prompts[start : start + batch_size], padding="max_length", truncation=True,
                           max_length=tokenizer.model_max_length, return_tensors="pt")
        out.append(encoder(tokens.input_ids.to(device))[0].float().cpu())
    return torch.cat(out)


def alphas_cumprod(beta_start: float, beta_end: float, num_train_timesteps: int) -> np.ndarray:
    """Return abar_t of SD v1's "scaled linear" schedule."""
    betas = np.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=np.float32) ** 2
    return np.cumprod(1.0 - betas, dtype=np.float32)


def add_noise(z: torch.Tensor, noise: torch.Tensor, abar_t: float) -> torch.Tensor:
    """Forward diffusion to timestep t: x_t = sqrt(abar_t) z + sqrt(1 - abar_t) noise."""
    return abar_t**0.5 * z + (1.0 - abar_t) ** 0.5 * noise

