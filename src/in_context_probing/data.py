import pandas as pd

from in_context_probing.utils.config import load_experiment
from in_context_probing.utils.paths import PROMPTS


def load_prompts() -> pd.DataFrame:
    """Load the I2P prompts selected by `prompts` in the config, indexed by their row in the benchmark (`case`)."""
    table = pd.read_csv(PROMPTS).rename_axis("case").query(load_experiment()["prompts"])
    table = table.rename(columns={"sd_seed": "seed", "sd_guidance_scale": "guidance"})
    return table.astype({"prompt": str, "seed": int, "guidance": float})[["prompt", "seed", "guidance"]]
