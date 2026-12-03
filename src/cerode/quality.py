"""COCO-10k utility (the protocol of AdvUnlearn): one image per caption at its seed, then FID and CLIP score.

The FID is computed as T2IBenchmark does (https://github.com/boomb0om/text2image-benchmark): centre crop, bicubic
resize to 299 px, the Inception network of pytorch-fid, and the Fréchet distance between Gaussian fits.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image
from transformers import CLIPModel, CLIPProcessor

from cerode.paths import CLIP, DATASETS
from cerode.sd import DEVICE, GenerationParams, generate_batches
from cerode.third_party.inception import InceptionV3

COCO = DATASETS / "coco_10k"
COCO_PROMPTS = COCO / "coco_10k.csv"  # case_number, prompt, evaluation_seed.
COCO_IMAGES = COCO / "images"
FID_STATS = COCO / "fid_stats_coco10k.npz"  # Written by `python -m cerode.download fid_stats`.

########################################################################################################################
# FID.


class InceptionInputs(Dataset):
    """Images as the Inception network reads them: centre crop, bicubic resize to 299 px, values in `[-1, 1]`."""

    def __init__(self, paths: Sequence[Path]):
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        image = np.array(Image.open(self.paths[i]).convert("RGB"))
        height, width = image.shape[:2]
        size, top, left = min(height, width), (height - min(height, width)) // 2, (width - min(height, width)) // 2
        crop = Image.fromarray(image[top : top + size, left : left + size])
        resized = np.asarray(crop.resize((299, 299), resample=Image.BICUBIC)).clip(0, 255).astype(np.uint8)
        return 2 * to_tensor(resized) - 1


@torch.no_grad()
def inception_statistics(
    paths: Sequence[Path], workers: int = 8, device: str = DEVICE
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and covariance of the images' 2048-dimensional Inception features."""
    inception = InceptionV3().to(device).eval()
    loader = DataLoader(InceptionInputs(paths), batch_size=64, shuffle=False, num_workers=workers)
    features = np.concatenate([inception(x.to(device))[0].squeeze(-1).squeeze(-1).cpu().numpy() for x in loader])
    return np.mean(features, axis=0), np.cov(features, rowvar=False)


def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    diff = mu1 - mu2
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():  # The product is almost singular.
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):  # Numerical error gives a slight imaginary component.
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def compute_fid_stats() -> None:
    """Write the Inception statistics of the COCO-10k images, the reference of the FID.

    On the GPU when there is one, else on the CPU (far slower): the download node may have no GPU.
    """
    images = sorted(p for p in COCO_IMAGES.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    device = DEVICE if torch.cuda.is_available() else "cpu"
    mu, sigma = inception_statistics(images, workers=0, device=device)
    np.savez(FID_STATS, mu=mu, sigma=sigma)


########################################################################################################################
# CLIP score.


class ClipScorer:
    """Mean CLIP logit of `(image, prompt)` pairs."""

    def __init__(self):
        self.model = CLIPModel.from_pretrained(CLIP).to(DEVICE).eval()
        self.processor = CLIPProcessor.from_pretrained(CLIP)

    @torch.no_grad()
    def score(self, paths: Sequence[Path], prompts: Sequence[str]) -> float:
        total = 0.0
        for start in range(0, len(paths), 32):
            images = [Image.open(path).convert("RGB") for path in paths[start : start + 32]]
            inputs = self.processor(
                text=list(prompts[start : start + 32]), images=images, return_tensors="pt", padding=True,
                truncation=True,
            ).to(DEVICE)  # fmt: skip
            total += self.model(**inputs).logits_per_image.diagonal().sum().item()
        return total / len(paths)


########################################################################################################################
# The benchmark.


def run_coco_benchmark(
    pipeline: Any, out: Path, clip_scorer: ClipScorer, generation: GenerationParams, n_samples: int | None = None
) -> dict:
    """Generate one image per COCO-10k caption into `out`, and return `{"fid", "clip_score"}` on that set."""
    rows = pd.read_csv(COCO_PROMPTS, dtype={"case_number": str}).iloc[:n_samples]
    paths = [out / f"{case_number}.png" for case_number in rows["case_number"]]
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:  # PNG encoding overlaps with the next pipeline call.
        saves = []
        for start, images in generate_batches(
            pipeline, rows["prompt"].tolist(), generation, seeds=rows["evaluation_seed"].tolist()
        ):
            images = images.cpu().float()
            saves += [pool.submit(save_image, image, path) for image, path in zip(images, paths[start:], strict=False)]
        for save in saves:
            save.result()
    reference = np.load(FID_STATS)
    return {
        "fid": frechet_distance(*inception_statistics(paths), reference["mu"], reference["sigma"]),
        "clip_score": clip_scorer.score(paths, rows["prompt"].tolist()),
    }
