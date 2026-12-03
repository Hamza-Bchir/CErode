import torch

from in_context_probing.sampling.diffusion import Sampler

IMAGE_SIZE = 512


def latent_mask(box: list[int], device) -> torch.Tensor:
    """Build the mask of a pixel box (left, top, right, bottom) at the latent resolution: 1 inside the box."""
    left, top, right, bottom = box
    assert all(v % 8 == 0 for v in box) and 0 <= left < right <= IMAGE_SIZE and 0 <= top < bottom <= IMAGE_SIZE, box
    mask = torch.zeros((1, 1, IMAGE_SIZE // 8, IMAGE_SIZE // 8), device=device)
    mask[..., top // 8 : bottom // 8, left // 8 : right // 8] = 1
    return mask


def inpaint(sampler: Sampler, unet, embeddings: torch.Tensor, original: torch.Tensor, noise: torch.Tensor,
            mask: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
    """Sample from `noise` with `unet`, keeping `original` outside the mask.

    After every step, the region outside the mask is replaced by the original latent at the noise level reached.
    """
    last = sampler.steps - 1
    # `scheduler.step` reads the scheduler's table of cumulative alphas, and `add_noise` below moves that table to
    # the GPU for good. A square root taken on the CPU and on the GPU can differ in the last bit, so the table is
    # moved here, before the first step: every step of every batch then reads it from the GPU, whatever the process
    # did before (without this line, only the first step of a process read it from the CPU).
    sampler.scheduler.alphas_cumprod = sampler.scheduler.alphas_cumprod.to(original.device)

    def paste_kept_region(step: int, latent: torch.Tensor) -> torch.Tensor:
        # The kept region at the noise level the sampler has reached: clean after the last step.
        next_t = sampler.timesteps[step + 1 : step + 2]
        kept = original if step == last else sampler.scheduler.add_noise(original, noise, next_t)
        return (1 - mask) * kept + mask * latent

    return sampler.denoise(unet, embeddings, noise, 0, sampler.steps, guidance, after_step=paste_kept_region)[0]
