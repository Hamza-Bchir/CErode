"""Where everything is read and written.

Importing this module points the Hugging Face and torch caches into `CACHE`, so import it before the Hugging Face
libraries. To keep the cache or the outputs on another disk, make `.cache` or `outputs` a symbolic link.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CACHE = ROOT / ".cache"  # Filled by `python -m cerode.download`.
OUTPUTS = ROOT / "outputs"  # Runs and evaluations.
RESULTS = ROOT / "results"  # Tables and figures of the probing analyses.
os.environ["HF_HOME"] = str(CACHE / "huggingface")
os.environ["TORCH_HOME"] = str(CACHE / "torch")

# Our UNets, the baselines, NudeNet, the WikiArt classifier, RECALL's reference image, and SD v1.4.
CHECKPOINTS = CACHE / "checkpoints"
SD_V14 = CHECKPOINTS / "stable-diffusion-v1-4"
LLAVAGUARD = CACHE / "models" / "llavaguard"
CLIP = CACHE / "models" / "clip-vit-base-patch32"
DATASETS = CACHE / "datasets"
BENCHMARKS = DATASETS / "benchmarks"  # The downloaded prompt sets of the evaluation.
DATA = ROOT / "data"  # The prompt sets shipped with the repository.
