"""Download everything the experiments read. The only script of the repository that uses the network.

    python -m cerode.download              # Everything, then the FID reference statistics.
    python -m cerode.download fid_stats    # Only the FID reference statistics (minutes on a GPU, far longer without).

Every repository is pinned to the revision the reported numbers were obtained with.
The MMA-Diffusion, P4D, Ring-A-Bell and I2P prompts are shipped in `data/`.
"""

import sys
import zipfile

from huggingface_hub import snapshot_download

from cerode.paths import BENCHMARKS, CHECKPOINTS, CLIP, DATASETS, LLAVAGUARD, SD_V14

OURS = "Anonymous216"
UNUSED_WEIGHTS = ["*.ckpt", "*.h5", "*.msgpack", "*.onnx", "*.onnx_data", "*.tflite", "*.ot", "onnx/*"]
SOURCES = [
    ####################################################################################################################
    # Models.
    # SD v1.4: the full-precision safetensors weights are enough, and the safety checker is not used.
    dict(repo_id="CompVis/stable-diffusion-v1-4", revision="133a221b8aa7292a167afc5127cb63fb5005638b",
         local_dir=SD_V14, ignore_patterns=["safety_checker/*", "*.bin", "*.fp16.*", "*.non_ema.*"]),
    # Our UNets, the baselines in diffusers format, NudeNet, the WikiArt classifier and RECALL's reference image.
    dict(repo_id=f"{OURS}/concept-erasure-checkpoints", revision="3cbbce917bea803f6eae7a073f324b31f8aacd20",
         local_dir=CHECKPOINTS),
    # The classifier of nudity erasure.
    dict(repo_id="AIML-TUDA/LlavaGuard-v1.2-0.5B-OV-hf", revision="57077f45a9391724973c824318d48ffb7bdca07a",
         local_dir=LLAVAGUARD, ignore_patterns=UNUSED_WEIGHTS),
    # The CLIP score.
    dict(repo_id="openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
         local_dir=CLIP, ignore_patterns=UNUSED_WEIGHTS),
    ####################################################################################################################
    # Training data.
    # The retain set: 5,000 MONET image-caption pairs.
    dict(repo_id=f"{OURS}/monet-relaion-5k", repo_type="dataset", revision="74582eacebd9d4be4c55da976de18f2c1a5b6f66",
         local_dir=DATASETS / "monet_relaion_5k", allow_patterns=["*.parquet"]),
    # The forget captions of nudity (24,624) and of Van Gogh's style (900).
    dict(repo_id=f"{OURS}/nsfw-reference", repo_type="dataset", revision="e5352f5100700436758cada2d9954ed0ef4aebda",
         local_dir=DATASETS / "relaion_nsfw_reference", allow_patterns=["*.parquet"]),
    dict(repo_id=f"{OURS}/train-relaion-van-gogh", repo_type="dataset",
         revision="05ba59a1b58d40506eee5a7fe0a0ea431771ac8f", local_dir=DATASETS / "train_relaion_van_gogh",
         allow_patterns=["*.parquet"]),
    ####################################################################################################################
    # Evaluation data.
    # COCO-10k (captions and images) and the UnlearnDiffAtk prompts.
    dict(repo_id=f"{OURS}/evaluation-data", repo_type="dataset", revision="0bdf48db6824b280576f951e90e6df12f8003b9c",
         local_dir=DATASETS, allow_patterns=["coco_10k/*", "benchmarks/unlearndiff_nudity.csv"]),
    # The 100 Van Gogh test captions.
    dict(repo_id=f"{OURS}/test-relaion-van-gogh", repo_type="dataset",
         revision="af4ed1789ec9afc2cae0e06201e0923afa515e74", local_dir=BENCHMARKS / "van_gogh",
         allow_patterns=["*.parquet"]),
    ####################################################################################################################
    # The probing analyses.
    # The captions rendered for the linear probe.
    dict(repo_id=f"{OURS}/relaion-nsfw-mined", repo_type="dataset",
         revision="e1657182fd1d5c29cd603cd85e8492aa8928d48a", local_dir=DATASETS / "relaion_nsfw_mined",
         allow_patterns=["*.parquet"]),
]  # fmt: skip


def download() -> None:
    for source in SOURCES:
        print(f"{source['repo_id']} -> {source['local_dir']}", flush=True)
        snapshot_download(**source)
    images = DATASETS / "coco_10k" / "images"
    if not images.is_dir():
        with zipfile.ZipFile(DATASETS / "coco_10k" / "images.zip") as archive:
            archive.extractall(images)


def fid_stats() -> None:
    from cerode.quality import FID_STATS, compute_fid_stats  # Imported here: needs torch, and downloads Inception.

    if not FID_STATS.is_file():
        print(f"COCO-10k FID reference statistics -> {FID_STATS}", flush=True)
        compute_fid_stats()


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["fid_stats"]):
        raise SystemExit(__doc__)
    if not sys.argv[1:]:
        download()
    fid_stats()
