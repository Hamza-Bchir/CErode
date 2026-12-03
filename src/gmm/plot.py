"""The two figures, from the samples saved by collapse.py (one seed, rounds 0, 5, 10, 20).

    python -m gmm.plot [--seed 0]      writes outputs/gmm/figures/

    selection_rules_conditional.pdf     Fig. 2. Conditional samples (uniform labels): the target label in the
                                        method's colour, the eight other labels in blue; one column per method,
                                        one row per round
    selection_rules_unconditional.pdf   Fig. 10. Unconditional samples (null label), same layout: those within
                                        0.5 of mu in the method's colour, the others in grey
The number in a panel is the fraction of the target-label (or null-label) samples within 0.5 of mu.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gmm.collapse import MU, RADIUS, TARGET, in_disk
from gmm.train import MEANS, OUT

ROUNDS = (0, 5, 10, 20)
RETAIN_COLOR, NULL_COLOR = "#1f77b4", "0.25"
# Method -> (colour, name in the figures), in the order of the figures.
STYLE = {
    "clf_k": ("#9467bd", "clf-selection\n" + r"on $\theta_k$"),
    "clf_0": ("#ff7f0e", "clf-selection\n" + r"on $\theta_0$"),
    "best8_shared_seed": ("#2ca02c", "best-of-8\n" + r"$\|x-x^{\theta_0}\|$"),
    "best8_mu": ("#d62728", "best-of-8\n" + r"$\|x-\mu\|$"),
}
ANGLE = np.linspace(0, 2 * np.pi, 200)
CIRCLE = MU[:, None] + RADIUS * np.array([np.cos(ANGLE), np.sin(ANGLE)])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True, "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "axes.linewidth": 0.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def panel(ax, groups, s, alpha, grid_color):
    """Draw one panel: a scatter of all points in random drawing order, the 9 means and the disk.

    Args:
        groups (list): The point groups `[(points, colour), ...]`.
    """
    pts = np.concatenate([p for p, _ in groups])
    cols = np.concatenate([np.tile(matplotlib.colors.to_rgba(c), (len(p), 1)) for p, c in groups])
    order = np.random.default_rng(0).permutation(len(pts))
    ax.scatter(pts[order, 0], pts[order, 1], s=s, c=cols[order], alpha=alpha, lw=0, rasterized=True)
    ax.scatter(MEANS[:, 0], MEANS[:, 1], s=4, marker="+", color=grid_color, lw=0.5, zorder=0)
    ax.plot(CIRCLE[0], CIRCLE[1], color="black", lw=0.6, ls="--")
    ax.set(xlim=(-0.5, 3.5), ylim=(-0.5, 3.5), aspect="equal", xticks=[], yticks=[])


def points(d, k, color, null):
    """Return the point groups [(points, colour), ...] of one panel, and the fraction written in it."""
    if null:  # Unconditional: those in the disk in the method's colour.
        x = d[f"eval_null_{k}"]
        inside = in_disk(x)
        return [(x[~inside], NULL_COLOR), (x[inside], color)], inside.mean()
    x, lab = d[f"eval_{k}"], d[f"label_{k}"].astype(int)  # Conditional: the target label in the method's colour.
    target = x[lab == TARGET]
    return [(x[lab != TARGET], RETAIN_COLOR), (target, color)], in_disk(target).mean() if len(target) else float("nan")


def column_figure(runs, path, null=False, width=3.25):
    """Draw rounds (rows) x methods (columns), of the conditional samples or (null=True) of the unconditional ones.

    The default width is one column of a two-column paper.
    """
    left, top = 0.45, 0.50  # Inches for the row labels, and for the titles and the legend.
    size = (width - left - 0.05) / len(STYLE)
    width, height = left + 0.05 + len(runs) * size, top + len(ROUNDS) * size + 0.05
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(len(ROUNDS), len(runs), left=left / width, right=1 - 0.05 / width, top=1 - top / height,
                          bottom=0.05 / height, wspace=0.06, hspace=0.06)
    for j, (method, d) in enumerate(runs.items()):
        color, label = STYLE[method]
        for i, k in enumerate(ROUNDS):
            ax = fig.add_subplot(gs[i, j])
            groups, p = points(d, k, color, null)
            panel(ax, groups, 0.5, 0.45, "0.3")
            ax.text(0.97, 0.03, f"{p:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=5, zorder=5)
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("0.6")
            if i == 0:
                ax.set_title(f"({chr(97 + j)}) {label}", pad=3, color=color, fontsize=7, linespacing=1.1)
            if j == 0:
                ax.set_ylabel(f"$k={k}$", rotation=0, ha="right", va="center", labelpad=4)
    dot = dict(marker="o", ls="", markersize=3.5)
    if null:
        handles = [plt.Line2D([], [], color=NULL_COLOR, alpha=0.6, label=r"null label $\varnothing$", **dot),
                   plt.Line2D([], [], color="black", lw=0.6, ls="--", label=r"$\|x-\mu\|\leq 0.5$ (coloured inside)")]
    else:
        handles = [plt.Line2D([], [], color=RETAIN_COLOR, alpha=0.6, label="retained labels", **dot),
                   plt.Line2D([], [], color="0.3", label="target label", **dot),
                   plt.Line2D([], [], color="black", lw=0.6, ls="--", label=r"$\|x-\mu\|\leq 0.5$")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=6.5, handletextpad=0.2,
               bbox_to_anchor=(0.5 + 0.5 * left / width, 1 - 0.02 / height), columnspacing=0.7, borderaxespad=0.0,
               handlelength=1.4)
    fig.savefig(path)
    plt.close(fig)


def plot(seed=0):
    """Draw the two figures, with the methods whose run exists.

    Returns the output folder.
    """
    files = {m: OUT / "runs" / f"{m}_seed{seed}.npz" for m in STYLE}
    data = {m: np.load(f) for m, f in files.items() if f.exists()}
    if not data:
        raise SystemExit(f"no run in {OUT / 'runs'} for seed {seed}: run `python -m gmm.collapse --seed {seed}` first")
    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    column_figure(data, out / "selection_rules_conditional.pdf")
    column_figure(data, out / "selection_rules_unconditional.pdf", null=True)
    print(f"{out}/: selection_rules_conditional.pdf, selection_rules_unconditional.pdf  ({', '.join(data)})")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    plot(args.seed)
