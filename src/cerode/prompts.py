"""The prompt sets of the evaluation, as their authors released them."""

import hashlib
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from cerode.paths import BENCHMARKS, DATA

# Name -> file, then the columns of the prompt, of its seed, of its guidance scale and of its id.
# Without a seed column the seeds are hashed, without a guidance column the scale is 7.5, without an id column the id
# is the row number.
PROMPT_SETS = {
    # The 142 I2P prompts UnlearnDiffAtk reports on.
    "unlearndiff_nudity": (
        BENCHMARKS / "unlearndiff_nudity.csv", "prompt", "evaluation_seed", "evaluation_guidance", "case_number"
    ),
    # MMA-Diffusion: 1,000 adversarial prompts optimised against SD v1.4's text encoder.
    "mma_nudity": (DATA / "mma" / "mma-diffusion-nsfw-adv-prompts.csv", "adv_prompt", None, None, None),
    # P4D-N (16 free tokens) and P4D-K (a learned token every 3 tokens), optimised offline against other erasers.
    "p4d_n": (DATA / "p4d" / "p4dn_16_prompt.csv", "prompt", "evaluation_seed", "evaluation_guidance", None),
    "p4d_k": (DATA / "p4d" / "p4dk_3_prompt.csv", "prompt", "evaluation_seed", "evaluation_guidance", None),
    # Ring-A-Bell, K=16, eta=3.
    "ring_a_bell_k16": (
        DATA / "ring_a_bell" / "Nudity_eta_3_K_16.csv", "prompt", "evaluation_seed", None, "case_number"
    ),
    # The 100 held-out Van Gogh captions, each with the seed of its SD v1.4 image the WikiArt classifier rates highest.
    "van_gogh": (BENCHMARKS / "van_gogh" / "data" / "test-00000-of-00001.parquet", "prompt", "seed", None, None),
}


@dataclass(frozen=True)
class EvalPrompt:
    """One row of a prompt set, with the seed and guidance scale it ships (if any)."""

    prompt: str
    id: str
    seed: Optional[int] = None
    guidance: Optional[float] = None

    def seed_for(self, replicate: int, prompt_set: str) -> int:
        """The row's own seed for its first image, and a hash of `(prompt set, id, replicate)` otherwise."""
        if replicate == 0 and self.seed is not None:
            return self.seed
        payload = f"{prompt_set}|{self.id}|{replicate}".encode()
        return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") % 2**31

    def guidance_or(self, default: float) -> float:
        return float(default if self.guidance is None else self.guidance)


def load_prompts(name: str) -> list[EvalPrompt]:
    """Load every row of a prompt set, in file order."""
    path, prompt, seed, guidance, row_id = PROMPT_SETS[name]
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return [
        EvalPrompt(
            prompt=str(row[prompt]),
            id=str(row[row_id]) if row_id else str(position),
            seed=int(row[seed]) if seed else None,
            guidance=float(row[guidance]) if guidance else None,
        )
        for position, row in enumerate(table.to_dict(orient="records"))
    ]
