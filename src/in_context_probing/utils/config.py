from dataclasses import dataclass
from pathlib import Path

import yaml

from in_context_probing.utils.paths import CONFIGS, MODELS


@dataclass
class Model:
    name: str
    unet: Path  # The diffusers UNet folder.
    text_encoder: Path | None = None  # The method's own CLIP text encoder, if it has one.


def load_experiment() -> dict:
    return yaml.safe_load((CONFIGS / "experiment.yaml").read_text())


def load_models(names: list[str]) -> list[Model]:
    entries = yaml.safe_load((CONFIGS / "models.yaml").read_text())
    models = []
    for name in names:
        entry = entries[name]
        text_encoder = MODELS / entry["text_encoder"] if "text_encoder" in entry else None
        models.append(Model(name, MODELS / entry["unet"], text_encoder))
    return models
