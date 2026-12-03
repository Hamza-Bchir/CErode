import numpy as np
import torch
import torch.nn.functional as F

from linear_probing.extraction.diffusion import add_noise
from linear_probing.utils import feature_dir

# Block name -> module inside diffusers' UNet2DConditionModel, with the native size of its map.
MODULE_OF_BLOCK = {
    "down2.res1": "down_blocks.2.resnets.1",  # 16x16.
    "down3.res1": "down_blocks.3.resnets.1",  # 8x8.
    "mid": "mid_block",  # 8x8.
    "up0.res2": "up_blocks.0.resnets.2",  # 8x8.
    "up1.res2": "up_blocks.1.resnets.2",  # 16x16.
}


def record_blocks(unet, blocks: list[str], pool: int) -> tuple[dict, list]:
    """Hook the blocks so that every forward pass stores their pooled outputs.

    After a forward pass, `outputs[block]` is that block's output pooled to `(B, 1280, pool, pool)`.
    Returns `(outputs, hooks)`; call `.remove()` on every hook when done.
    """
    outputs = {}
    modules = dict(unet.named_modules())

    def save_as(block):
        def hook(module, inputs, output):
            outputs[block] = F.adaptive_avg_pool2d(output.float(), pool)
        return hook

    hooks = [modules[MODULE_OF_BLOCK[block]].register_forward_hook(save_as(block)) for block in blocks]
    return outputs, hooks


@torch.no_grad()
def extract(unet, z: np.ndarray, noise: np.ndarray, embeddings: torch.Tensor, t: int, abar_t: float,
            blocks: list[str], pool: int, batch_size: int, device) -> dict[str, np.ndarray]:
    """Extract the features of every image at timestep `t`: `{block: (n, 1280, pool, pool) float16}`.

    The UNet runs in bf16.

    Args:
        z (np.ndarray): `(n, 4, 64, 64)` latents of the images.
        noise (np.ndarray): `(n, 4, 64, 64)` noise added to them.
        embeddings (torch.Tensor): `(n, 77, 768)` prompt embeddings, or `(1, 77, 768)` when all images share one prompt.
        abar_t (float): Cumulative alpha of timestep `t`.
    """
    n = len(z)
    features = {block: np.zeros((n, 1280, pool, pool), dtype=np.float16) for block in blocks}
    outputs, hooks = record_blocks(unet, blocks, pool)
    for start in range(0, n, batch_size):
        rows = slice(start, min(start + batch_size, n))
        size = rows.stop - rows.start
        z_batch = torch.from_numpy(z[rows].astype(np.float32)).to(device)
        noise_batch = torch.from_numpy(noise[rows].astype(np.float32)).to(device)
        x_t = add_noise(z_batch, noise_batch, abar_t)
        text = embeddings.expand(size, -1, -1) if len(embeddings) == 1 else embeddings[rows]
        timestep = torch.full((size,), t, dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            unet(x_t, timestep, encoder_hidden_states=text.to(device))
        for block in blocks:
            if not torch.isfinite(outputs[block]).all():
                raise RuntimeError(f"non-finite activations at {block}")
            features[block][rows] = outputs[block].cpu().numpy()
    for hook in hooks:
        hook.remove()
    return features


def features_exist(model: str, conditioning: str, t: int, blocks: list[str]) -> bool:
    return all((feature_dir(model, conditioning, t) / f"{block}.npy").exists() for block in blocks)


def load_features(model: str, conditioning: str, t: int, block: str) -> np.ndarray:
    """Load a block's cached features, flattened to `(n_images, 5120)` float32."""
    x = np.load(feature_dir(model, conditioning, t) / f"{block}.npy")
    return x.reshape(len(x), -1).astype(np.float32)
