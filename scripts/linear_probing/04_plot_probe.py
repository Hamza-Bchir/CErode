"""Draw the figures of the linear probe (Fig. 4 and Fig. 9)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from linear_probing.utils import RESULTS, load_experiment

cfg = load_experiment()
blocks = cfg["blocks"]

# Model -> (legend name, colour, marker).
STYLE = {
    "esd":        ("ESD",           "#2a78d6", "o"),
    "salun":      ("SalUn",         "#6e3b12", "s"),  # Dark brown: orange (#eb6834) was too close to CErode's red.
    "uce":        ("UCE",           "#1baf7a", "^"),
    "spm":        ("SPM",           "#eda100", "v"),
    "advunlearn": ("AdvUnlearn",    "#e87ba4", "o"),
    "des":        ("DES",           "#008300", "s"),
    "safeclip":   ("SafeCLIP",      "#6250d6", "^"),
    "cerode":     ("CErode (ours)", "#e34948", "D"),
}
ROW_NAME = {"empty": "uncond.", "own": "prompt-cond."}
TEXT = {"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
              "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
              "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42}


def draw_paper(timesteps: list[int], name: str) -> None:
    """Draw the figure of the paper: 6.875 x 2.3 inches (full text width) for 4 timesteps, wider for more.

    Every panel has its own y-axis, zoomed on the methods and SD. Chance (1/7) is not drawn.
    """
    conditionings = cfg["conditionings"]
    methods = [model for model in STYLE if model in cfg["models"]]
    line = {model: dict(label=label, color=colour, marker=marker, markersize=2.5, markeredgecolor="white",
                        markeredgewidth=0.35, linewidth=1.0)
            for model, (label, colour, marker) in STYLE.items()}
    line[cfg["reference"]] = dict(label="SD v1.4", color="#1a1a1a", linestyle=(0, (5, 2.5)), linewidth=1.0)

    with plt.rc_context(TEXT):
        # 6.875 inches for 4 timesteps, and 1.6465 more per extra timestep: every panel stays 1.30 inches wide.
        width = 6.875 + 1.6465 * (len(timesteps) - 4)
        fig, axes = plt.subplots(len(conditionings), len(timesteps), sharex=True, squeeze=False, figsize=(width, 2.3),
                                 layout="constrained")
        # With these values the gap between two panels is about 0.28 of their width and 0.10 of their height.
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.04)
        x = range(len(blocks))
        for row, conditioning in enumerate(conditionings):
            for column, t in enumerate(timesteps):
                ax = axes[row, column]
                summary = pd.read_csv(RESULTS / "probe" / conditioning / f"t{t:04d}" / "summary.csv")
                summary = summary.set_index(["model", "block"])
                low, high = 1.0, 0.0
                for model in methods + [cfg["reference"]]:  # Drawn in this order: SD ends on top.
                    accuracy = summary.loc[model].loc[blocks, "balanced_accuracy"]
                    ax.plot(x, accuracy, **line[model])
                    low, high = min(low, accuracy.min()), max(high, accuracy.max())
                ax.set_ylim(low - 0.1 * (high - low), high + 0.1 * (high - low))  # The curves of the panel, plus 10%.
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], min_n_ticks=3))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.grid(axis="y", linewidth=0.3, alpha=0.4)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                # Short block names, e.g., d2, u0.
                short = [block.split(".")[0].replace("down", "d").replace("up", "u") for block in blocks]
                ax.set_xticks(list(x), short)
                ax.set_xlim(-0.5, len(blocks) - 0.5)
                if row == 0:
                    ax.set_title(f"t = {t}", pad=2)
            axes[row, 0].set_ylabel(ROW_NAME[conditioning])
        fig.supylabel("balanced accuracy", fontsize=8)

        handles = [plt.Line2D([], [], **line[model]) for model in [cfg["reference"]] + methods]
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False, handlelength=1.4,
                   columnspacing=0.9, handletextpad=0.4)
        (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(RESULTS / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)


draw_paper([100, 400, 700, 900], "probe_paper")
draw_paper(cfg["timesteps"], "probe_paper_all_timesteps")
