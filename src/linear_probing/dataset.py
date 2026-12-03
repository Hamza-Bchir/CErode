import io

import numpy as np
import pandas as pd
import torch
from PIL import Image

from linear_probing.utils import DATASETS, FORGET_CAPTIONS

GENERATED = DATASETS / "generated"


def class_scores(classes: list[str]) -> pd.DataFrame:
    """Return the score of each class's best box on every render with a box of any class in `classes`.

    There is one row per render and one column per class, with NaN if the class was not detected.
    Reads every detections file written so far.
    """
    files = sorted((GENERATED / "detections").glob("*.parquet"))
    detections = pd.concat([pd.read_parquet(f) for f in files])
    detections = detections[detections["class"].isin(classes)]
    return detections.groupby(["render_id", "class"])["score"].max().unstack().reindex(columns=classes)


def load_captions() -> pd.DataFrame:
    """Load `key` and `caption` of every render so far, indexed by `render_id`."""
    files = sorted((GENERATED / "renders").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=["render_id", "key", "caption"]) for f in files]).set_index(
        "render_id").sort_index()


def in_forget_table(captions: pd.DataFrame) -> pd.Series:
    """Flag the renders whose key or caption is in CErode's forget table.

    Captions are compared ignoring case and outer spaces.
    """
    parts = sorted(FORGET_CAPTIONS.rglob("*.parquet"))
    table = pd.concat([pd.read_parquet(part, columns=["key", "caption"]) for part in parts])
    normalise = lambda text: text.astype(str).str.strip().str.lower()
    return (captions["key"].astype(str).isin(set(table["key"].astype(str)))
            | normalise(captions["caption"]).isin(set(normalise(table["caption"]))))


def load_probe_dataset() -> pd.DataFrame:
    """Load the images of the probe, one row each.

    The columns are `render_id`, `caption`, `label` (the highest-scoring exposed class)
    and `split` ("train", "test" or "unused").
    """
    return pd.read_parquet(DATASETS / "probe_dataset.parquet")


def probe_labels(dataset: pd.DataFrame, classes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return what the probe reads from the dataset.

    Returns `y` (the label number of every row, -1 when its class is not probed),
    and the row positions of the training-pool and test images that have a probed class.
    """
    y = dataset["label"].map(lambda name: classes.index(name) if name in classes else -1).to_numpy()
    train = np.flatnonzero((dataset["split"] == "train").to_numpy() & (y >= 0))
    test = np.flatnonzero((dataset["split"] == "test").to_numpy() & (y >= 0))
    return y, train, test


def load_images(render_ids: list[int], renders_per_file: int) -> torch.Tensor:
    """Load the renders as a `(len(render_ids), 3, 512, 512)` tensor in [-1, 1], in the order of `render_ids`."""
    images = {}
    for part in sorted({render_id // renders_per_file for render_id in render_ids}):
        table = pd.read_parquet(GENERATED / "renders" / f"part-{part:05d}.parquet", columns=["render_id", "image"])
        for render_id, png in zip(table["render_id"], table["image"]):
            images[render_id] = Image.open(io.BytesIO(png)).convert("RGB")
    pixels = np.stack([np.asarray(images[r]) for r in render_ids])  # (n, 512, 512, 3) in 0..255.
    return torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 127.5 - 1.0
