import json
import os
from pathlib import Path

import numpy as np
import torch


def write_atomic(path: Path, write) -> None:
    """Write to a temporary file, then rename it, so that an interrupted run leaves no partial file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as file:
        write(file)
    os.replace(tmp, path)


def save_latents(path: Path, latents: dict[str, torch.Tensor], dtype=np.float32) -> None:
    arrays = {name: z.float().cpu().numpy().astype(dtype) for name, z in latents.items()}
    write_atomic(path, lambda file: np.savez(file, **arrays))


def load_latent(path: Path, name: str) -> torch.Tensor:
    return torch.from_numpy(np.load(path)[name].astype(np.float32))


def save_json(path: Path, content) -> None:
    write_atomic(path, lambda file: file.write(json.dumps(content, indent=1).encode()))
