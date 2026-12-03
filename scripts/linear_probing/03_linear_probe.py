"""Fit the linear probes, and compute their balanced accuracy with bootstrap intervals."""

import argparse

import numpy as np
import torch

from linear_probing.analysis.bootstrap import summarize
from linear_probing.analysis.probe import balanced_training_sets, run_probe
from linear_probing.dataset import load_probe_dataset, probe_labels
from linear_probing.extraction.features import load_features
from linear_probing.utils import RESULTS, load_experiment

cfg = load_experiment()
parser = argparse.ArgumentParser()
parser.add_argument("--conditionings", nargs="+", default=cfg["conditionings"])
parser.add_argument("--timesteps", nargs="+", type=int, default=cfg["timesteps"])
args = parser.parse_args()

device = torch.device("cuda")
settings = cfg["probe"]

########################################################################################################################
# Labels (the position of the class in `dataset.classes`) and the train / test images (row positions).
y, train, test = probe_labels(load_probe_dataset(), cfg["dataset"]["classes"])
print(f"{len(train)} training-pool images, {len(test)} test images; test images per class: {np.bincount(y[test])}")

# Training sets, shared by every model and block.
training_sets = balanced_training_sets(y, train, settings["images_per_class"], settings["training_sets"], cfg["seed"])

for conditioning in args.conditionings:
    for t in args.timesteps:
        out = RESULTS / "probe" / conditioning / f"t{t:04d}"

        # Fit (skipping what is already on disk).
        log_probs = {}
        for model in cfg["models"]:
            for block in cfg["blocks"]:
                path = out / "scores" / model / f"{block}.npz"
                if not path.exists():
                    x = load_features(model, conditioning, t, block)
                    test_log_probs = run_probe(x, y, training_sets, test, settings, device)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, test_log_probs=test_log_probs)
                    print(f"{conditioning} t={t} {model} {block}: fitted", flush=True)
                log_probs[model, block] = np.load(path)["test_log_probs"]

        # Statistics.
        summary = summarize(log_probs, y[test], cfg["reference"], settings["bootstrap"]["resamples"],
                            settings["bootstrap"]["confidence"], cfg["seed"])
        summary.to_csv(out / "summary.csv", index=False)
        print(f"\n{conditioning} t={t}: balanced accuracy (rows: model, columns: block)")
        print(summary.pivot(index="model", columns="block", values="balanced_accuracy")
              .loc[cfg["models"], cfg["blocks"]].round(3).to_string(), "\n", flush=True)
