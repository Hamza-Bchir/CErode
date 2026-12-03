from dataclasses import dataclass
from pathlib import Path

import yaml

from cerode import paths

CONFIGS = paths.ROOT / "scripts" / "linear_probing" / "configs"
MODELS = paths.CHECKPOINTS  # SD v1.4, the unlearned models and NudeNet.
CAPTIONS = paths.DATASETS / "relaion_nsfw_mined"  # The captions to render.
FORGET_CAPTIONS = paths.DATASETS / "relaion_nsfw_reference"  # CErode's forget captions, left out of the probe.
CACHE = paths.CACHE / "linear_probing"
DATASETS = CACHE / "datasets"  # The renders, their detections and the probe dataset.
LATENTS = CACHE / "latents"
FEATURES = CACHE / "features"
RESULTS = paths.RESULTS / "linear_probing"


def feature_dir(model: str, conditioning: str, t: int) -> Path:
    return FEATURES / "probe" / model / conditioning / f"t{t:04d}"


@dataclass
class Model:
    name: str
    unet: Path  # The diffusers UNet folder.
    text_encoder: Path | None = None  # The method's own CLIP text encoder, if it has one.


def load_experiment() -> dict:
    return yaml.safe_load((CONFIGS / "experiment.yaml").read_text())


def load_models(names: list[str]) -> list[Model]:
    """Load the entries of `models.yaml` called `names`, in that order, with absolute paths."""
    entries = yaml.safe_load((CONFIGS / "models.yaml").read_text())
    models = []
    for name in names:
        entry = entries[name]
        text_encoder = MODELS / entry["text_encoder"] if "text_encoder" in entry else None
        models.append(Model(name, MODELS / entry["unet"], text_encoder))
    return models
