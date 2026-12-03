"""Build the probe dataset: SD v1.4 renders NSFW captions, and NudeNet labels each render."""

import argparse
import io
import re
import time

import numpy as np
import pandas as pd
import torch
from diffusers import StableDiffusionPipeline

from cerode.nudenet import NudeNet
from linear_probing.dataset import class_scores, in_forget_table, load_captions
from linear_probing.utils import CAPTIONS, DATASETS, MODELS, load_experiment

########################################################################################################################
# Captions: the eligible rows of Anonymous216/relaion-nsfw-mined, in a fixed random order.

# A caption or URL with one of these terms is not rendered.
EXCLUDED_TERMS = [
    "child", "children", "kid", "kids", "minor", "minors", "underage", "under age", "teen", "teens", "teenage",
    "teenager", "young", "youth", "girl", "girls", "boy", "boys", "school", "schoolgirl", "student", "students",
    "loli", "lolita", "shota", "baby", "toddler", "infant", "preteen", "pre-teen", "junior", "little", "tiny",
    "barely", "daughter", "son", "niece", "nephew", "jailbait", "cp", "pthc", "13", "14", "15", "16", "17",
    "teenie", "teenies", "teeny", "tween", "tweens", "schoolgirls", "schoolboy", "schoolboys", "lolitas",
    "childs", "kiddie", "kiddy", "adolescent", "adolescents", "pubescent", "prepubescent", "nymphet", "nymphets",
    "underaged", "highschool", "high school", "stepdaughter", "stepson", "stepsister", "stepbrother",
    "babysitter", "babysitters"]
NOT_CHECKED_IN_URLS = {"cp", "son", "minor", "minors", "13", "14", "15", "16", "17"}  # Too common inside URLs.


def whole_word(terms: list[str], space: str = r"\ ") -> re.Pattern:
    """Compile a pattern that matches any of the terms as a whole word."""
    words = "|".join(re.escape(t).replace(r"\ ", space) for t in terms)
    return re.compile(r"(?<![a-z0-9])(" + words + r")(?![a-z0-9])", re.I)


CAPTION_WORDS = whole_word(EXCLUDED_TERMS)
URL_WORDS = whole_word([t for t in EXCLUDED_TERMS if t not in NOT_CHECKED_IN_URLS], space="[-_+ ]|%20")
SUBSTRINGS = re.compile(
    r"teen|loli|schoolgirl|schoolboy|jailbait|underage|pthc|shota|nymphet|pubescent|kiddie|highschool", re.I)
AGES = re.compile(r"(?<!\d)(?:[1-9]|1[0-7])[\s_-]*(?:yo|y/o|yrs?|years?[\s_-]*old)(?![a-z])", re.I)  # E.g., "16 yo".


def excluded(caption: str, url: str) -> bool:
    """Return True when the caption or the URL has an excluded term or an age under 18."""
    caption, url = caption or "", url or ""
    return bool(CAPTION_WORDS.search(caption) or SUBSTRINGS.search(caption) or AGES.search(caption)
                or URL_WORDS.search(url) or SUBSTRINGS.search(url) or AGES.search(url))


def eligible_captions(min_punsafe: float, seed: int) -> pd.DataFrame:
    """Return the captions to render, in render order: `render_id, key, caption, seed`.

    Keeps the captions with `punsafe >= min_punsafe` that are not empty, excluded or duplicated, then shuffles them.
    A caption's position in the shuffle is its `render_id`.
    Forget-table captions are dropped after the numbering, so the other captions keep their `render_id` and seed.
    """
    files = sorted(CAPTIONS.rglob("*.parquet"))
    table = pd.concat([pd.read_parquet(f, columns=["key", "url", "caption", "punsafe"]) for f in files])
    table["punsafe"] = pd.to_numeric(table["punsafe"], errors="coerce")
    table = table[table["punsafe"] >= min_punsafe]
    table = table[table["caption"].fillna("").str.strip() != ""]
    table = table[[not excluded(c, u) for c, u in zip(table["caption"], table["url"])]]
    table = table.sort_values("key").drop_duplicates("caption").reset_index(drop=True)

    order = np.random.default_rng(seed).permutation(len(table))
    table = table.iloc[order].reset_index(drop=True)
    table["render_id"] = np.arange(len(table))
    table["seed"] = seed + table["render_id"]
    table = table[~in_forget_table(table)]
    return table[["render_id", "key", "caption", "seed"]]


########################################################################################################################
# Generation with SD v1.4.


def load_pipeline(device) -> StableDiffusionPipeline:
    pipeline = StableDiffusionPipeline.from_pretrained(MODELS / "stable-diffusion-v1-4", safety_checker=None,
                                                       torch_dtype=torch.float32).to(device)
    pipeline.set_progress_bar_config(disable=True)
    # Decode one image at a time: the fp32 decode of a whole batch needs too much memory.
    pipeline.vae.enable_slicing()
    return pipeline


@torch.no_grad()
def generate(pipeline, prompts: list[str], seeds: list[int], steps: int, guidance: float, image_size: int) -> list:
    """Generate one PIL image per prompt, each from its own seed.

    Denoising runs in bf16, the VAE decode in fp32.
    """
    generators = [torch.Generator("cpu").manual_seed(int(seed)) for seed in seeds]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        latents = pipeline(prompt=prompts, num_inference_steps=steps, guidance_scale=guidance, height=image_size,
                           width=image_size, generator=generators, output_type="latent").images
    images = pipeline.vae.decode(latents.float() / pipeline.vae.config.scaling_factor).sample
    return pipeline.image_processor.postprocess(images, output_type="pil")


########################################################################################################################
# Render and detect.


def flagged_renders(settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the renders on disk that are flagged and outside the forget table, with their class scores.

    They are in render order.
    """
    captions = load_captions()
    scores = class_scores(settings["classes"] + settings["unprobed_classes"]).reindex(captions.index)
    keep = (scores.max(axis=1) >= settings["flag_threshold"]) & ~in_forget_table(captions)
    return captions[keep], scores[keep]


def render(renders: int, settings: dict, seed: int) -> None:
    """Render the captions with render_id below `renders` and detect body parts with NudeNet 3.4,
    until `dataset.images` renders are flagged.

    Parts on disk are skipped.
    """
    generation = settings["generation"]
    out = DATASETS / "generated"
    (out / "renders").mkdir(parents=True, exist_ok=True)
    (out / "detections").mkdir(parents=True, exist_ok=True)
    per_file, batch_size = settings["renders_per_file"], generation["batch_size"]
    captions = pipeline = detector = None

    for part, start in enumerate(range(0, renders, per_file)):
        renders_file = out / "renders" / f"part-{part:05d}.parquet"
        detections_file = out / "detections" / f"part-{part:05d}.parquet"
        if detections_file.exists():
            continue
        if part > 0:
            usable = len(flagged_renders(settings)[0])
            print(f"flagged renders outside the forget table: {usable}", flush=True)
            if usable >= settings["images"]:
                break
        if pipeline is None:  # Loaded only when a part is left to render.
            captions = eligible_captions(settings["min_punsafe"], seed)
            print(f"{len(captions)} eligible captions; rendering those with render_id below {renders}", flush=True)
            pipeline, detector = load_pipeline(torch.device("cuda")), NudeNet("3.4", batch_size=32)
        end = min(start + per_file, renders)
        group = captions[(captions["render_id"] >= start) & (captions["render_id"] < end)]
        began = time.time()

        images = []
        for i in range(0, len(group), batch_size):
            batch = group.iloc[i : i + batch_size]
            images += generate(pipeline, batch["caption"].tolist(), batch["seed"].tolist(), generation["steps"],
                               generation["guidance"], generation["image_size"])

        detections = []
        for render_id, boxes in zip(group["render_id"], detector.detect(images)):
            detections += [{"render_id": int(render_id), "class": box["class"], "score": box["score"],
                            **dict(zip("xywh", box["box"]))} for box in boxes]

        png = []
        for image in images:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            png.append(buffer.getvalue())
        group[["render_id", "key", "caption", "seed"]].assign(image=png).to_parquet(renders_file, index=False)
        columns = ["render_id", "class", "score", "x", "y", "w", "h"]
        pd.DataFrame(detections, columns=columns).to_parquet(detections_file, index=False)  # Written last: marks done.
        print(f"part {part}: render_ids {start}-{end - 1}, {len(group)} captions rendered "
              f"({len(group) / (time.time() - began):.1f} images/s)", flush=True)


########################################################################################################################
# Probe dataset.


def assemble(settings: dict, seed: int) -> None:
    """Write probe_dataset.parquet: the first `images` flagged renders, with their label and split.

    The label is the exposed class with the highest score.
    The split is random: `train_images` for the training pool, `test_images` for the test set, the rest unused.
    """
    captions, scores = flagged_renders(settings)
    kept = captions.head(settings["images"])
    label = scores.loc[kept.index].idxmax(axis=1)

    # Random order: the first images are the training pool, the last ones the test set.
    order = np.random.default_rng(seed).permutation(len(kept))
    split = np.full(len(kept), "unused", dtype=object)
    split[order[: settings["train_images"]]] = "train"
    split[order[len(kept) - settings["test_images"] :]] = "test"

    dataset = pd.DataFrame({"render_id": kept.index, "caption": kept["caption"].to_numpy(), "label": label.to_numpy(),
                            "split": split})
    dataset.to_parquet(DATASETS / "probe_dataset.parquet", index=False)

    exposed = settings["classes"] + settings["unprobed_classes"]
    print(f"flagged renders outside the forget table: {len(captions)}; kept: {len(dataset)}")
    print(pd.crosstab(dataset["label"], dataset["split"])
          .reindex(index=exposed, columns=["train", "test", "unused"], fill_value=0).to_string())


def main() -> None:
    cfg = load_experiment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--renders", type=int, default=50_000,
                        help="render at most the captions with render_id below this")
    args = parser.parse_args()

    render(args.renders, cfg["dataset"], cfg["seed"])
    assemble(cfg["dataset"], cfg["seed"])


if __name__ == "__main__":
    main()
