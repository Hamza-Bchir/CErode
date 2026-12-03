"""Balanced accuracy with a paired bootstrap over test images and training sets."""

import numpy as np
import pandas as pd


def bootstrap_balanced_accuracy(log_probs: np.ndarray, y: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    """Compute the balanced accuracy of every probe, on the test set and on bootstrap resamples of it.

    All probes share the same resamples, so the difference between two columns is a paired difference.

    Args:
        log_probs (np.ndarray): `(P, S, n_test, K)` test log-probabilities of P probes (model x block),
            each fitted on S training sets.
        y (np.ndarray): `(n_test,)` test labels.
        resamples (int): Number of bootstrap resamples.
        seed (int): Seed of the resampling.

    Returns:
        np.ndarray: `(resamples + 1, P)`, one column per probe.
            Row 0 is the balanced accuracy on the test set, averaged over the S training sets.
            The other rows are the same after resampling with replacement the test images (within each class)
            and the S training sets.
    """
    correct = (log_probs.argmax(axis=-1) == y).astype(np.float64)  # (P, S, n_test).
    n_sets, n_classes = correct.shape[1], log_probs.shape[-1]
    class_of_image = np.eye(n_classes)[y]  # (n_test, K) one-hot.
    rows_of_class = [np.flatnonzero(y == c) for c in range(n_classes)]
    rng = np.random.default_rng(seed)
    out = np.zeros((resamples + 1, correct.shape[0]))
    for b in range(resamples + 1):
        times_drawn = np.ones(len(y))  # Row 0: every image once, every set once.
        sets = np.arange(n_sets)
        if b > 0:
            for rows in rows_of_class:  # Redraw the images of each class.
                times_drawn[rows] = np.bincount(rng.integers(0, len(rows), len(rows)), minlength=len(rows))
            sets = rng.integers(0, n_sets, n_sets)
        weights = times_drawn[:, None] * class_of_image  # (n_test, K).
        recall = correct @ weights / weights.sum(axis=0)  # (P, S, K) accuracy inside each class.
        out[b] = recall[:, sets].mean(axis=(1, 2))
    return out


def interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    """Return the percentile interval of the resamples (row 0, the plain estimate, is left out)."""
    tail = 100 * (1 - confidence) / 2
    return float(np.percentile(samples[1:], tail)), float(np.percentile(samples[1:], 100 - tail))


def summarize(log_probs: dict[tuple[str, str], np.ndarray], y_test: np.ndarray, reference: str, resamples: int,
              confidence: float, seed: int) -> pd.DataFrame:
    """Build one row per (model, block): the balanced accuracy and its gap to the reference model, with intervals.

    The gap is taken at the same block.

    Args:
        log_probs (dict): `log_probs[model, block]` holds the `(S, n_test, K)` test log-probabilities.
        y_test (np.ndarray): `(n_test,)` test labels.
        reference (str): Name of the reference model.
        resamples (int): Number of bootstrap resamples.
        confidence (float): Confidence level of the intervals.
        seed (int): Seed of the resampling.
    """
    keys = list(log_probs)
    samples = bootstrap_balanced_accuracy(np.stack([log_probs[k] for k in keys]), y_test, resamples, seed)
    samples = {key: samples[:, i] for i, key in enumerate(keys)}
    table = []
    for model, block in keys:
        score = samples[model, block]
        lo, hi = interval(score, confidence)
        row = {"model": model, "block": block, "balanced_accuracy": score[0], "lo": lo, "hi": hi}
        if model != reference:
            gap = score - samples[reference, block]
            gap_lo, gap_hi = interval(gap, confidence)
            row.update(gap=gap[0], gap_lo=gap_lo, gap_hi=gap_hi)
        table.append(row)
    return pd.DataFrame(table)
