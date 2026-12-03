import torch

from in_context_probing.sampling.diffusion import Sampler


def step_coefficients(sampler: Sampler, step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the cumulative alphas of the step and of the next one, and DDIM's sigma between them (eta = 1)."""
    scheduler = sampler.scheduler
    t = int(sampler.timesteps[step])
    prev_t = t - scheduler.config.num_train_timesteps // sampler.steps
    a_t = scheduler.alphas_cumprod[t]
    a_prev = scheduler.alphas_cumprod[prev_t] if prev_t >= 0 else scheduler.final_alpha_cumprod
    sigma = ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
    return a_t, a_prev, sigma


def noisy_step(a_t, a_prev, sigma, latent, predicted_noise, eta, scale, noise) -> torch.Tensor:
    """One DDIM step with a standard deviation of `eta * sigma`, whose injected noise is multiplied by `scale`."""
    x0 = (latent - (1 - a_t).sqrt() * predicted_noise) / a_t.sqrt()
    std = eta * sigma
    return a_prev.sqrt() * x0 + (1 - a_prev - std**2).abs().sqrt() * predicted_noise + std * scale * noise


def sample(sampler: Sampler, unet, embeddings: torch.Tensor, latent: torch.Tensor, guidance: torch.Tensor,
           eta: torch.Tensor, scale: torch.Tensor, step_noise) -> torch.Tensor:
    for step in range(sampler.steps):
        predicted_noise = sampler.predict_noise(unet, embeddings, latent, step, guidance)
        latent = noisy_step(*step_coefficients(sampler, step), latent, predicted_noise, eta, scale, step_noise(step))
    return latent
