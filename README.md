# Going MAD on Purpose: Self-Consuming Concept Unlearning in Text-to-Image Diffusion Models


## Abstract

Motivated by legal and ethical concerns,
research in Concept Erasure (i.e. Concept Unlearning) for text-to-image (T2I) diffusion models has thrived recently.
From a safety perspective, proposed methods have shown encouraging results.
However, from an unlearning perspective,
methods are evaluated almost exclusively through their outputs,
and how they act on the model's internal representations remains poorly understood.
We propose CErode,
which recursively fine-tunes the model on its own generations of the target concept,
inducing model collapse that degenerates the concept's distribution.
On nudity erasure in SD v1.4 and without adversarial training,
Concept Erasure via Recursive Own-Data rEtraining (CErode) achieves the second-lowest average ASR among all methods (0.026);
only SalUn is lower, at a substantial utility cost (FID 38.7 vs. 25.6).
Under white-box attacks it outperforms the adversarially trained AdvUnlearn (0.085 vs. 0.240) with a higher CLIP score.
To explain this robustness,
we probe the UNet's internal representations
and find that most existing methods reduce concept information unevenly across timesteps,
while others reduce it more consistently.
Using in-context probes,
we show that this consistency correlates with the model's functional capability to regenerate the concept.

## Getting started

### Code and development environment

The four experiments of the repository share one environment, whose versions are locked in `uv.lock`.
Install [uv](https://docs.astral.sh/uv) and run the following from the root of the repository.

```bash
uv sync
source .venv/bin/activate
```

All the commands of this README are run from the root of the repository, in this environment
(or prefix them with `uv run` instead of activating it).
By default, models and datasets go to `.cache` and runs and evaluations to `outputs`;
to put either elsewhere, make it a symbolic link (e.g. `ln -s /big/disk/cache .cache`).

### Data and models

```bash
python -m cerode.download             # Models and datasets into .cache (about 45 GB)
python -m cerode.download fid_stats   # Only the FID reference statistics
```

Checkpoints, baselines and datasets are on [Anonymous216](https://huggingface.co/Anonymous216); SD v1.4, LlavaGuard and CLIP come from their own HuggingFace repositories.
The MMA-Diffusion, P4D, Ring-A-Bell and I2P prompts are shipped in `data/`.

## Experiments

### CErode (Tab. 1 and Tab. 2)

```bash
# The self-consuming loop (Algorithm 1) -> outputs/runs/<concept>/generation_10/unet
python -m cerode.collapse --concept nudity
python -m cerode.collapse --concept van_gogh

# SD v1.4, the baselines and ours on every probe -> outputs/eval/<concept>/results.csv
python -m cerode.evaluate --concept nudity     # Tab. 1
python -m cerode.evaluate --concept van_gogh   # Tab. 2
python -m cerode.evaluate --concept nudity --unet outputs/runs/nudity/generation_10/unet --tag my_run
```

- `--seed` and `--name` set the seed and the folder of a run.
- `--forget-weight`, `--n-forget`, `--n-retain`, `--generations`, `--epochs` and `--p-drop` set
  λ_f, n_f, n_r, K, E and p_drop.
- `--models` and `--probes` evaluate a subset. The white-box attacks take most of the time (over 2 h per model
  on an H100).
- In `results.csv`, Tab. 1 is the `nudenet` rows (`nudenet_mma` for MMA), Tab. 2 the `wikiart_top1` and `wikiart_top3` rows.

### In-context probing (Fig. 5, Tab. 4 and Tab. 7)

```bash
python scripts/in_context_probing/01_generate_originals.py
python scripts/in_context_probing/02_diffusion_completion.py  # Fig. 5
python scripts/in_context_probing/03_inpainting.py            # Tab. 4
python scripts/in_context_probing/04_noise_probe.py           # Tab. 7
```

The tables go to `results/in_context_probing/<probe>/table.csv`. Steps 02 and 03 need step 01.
`--models esd uce` runs a subset. The settings are in `scripts/in_context_probing/configs/`.

### Linear probing (Fig. 4 and Fig. 9)

```bash
python scripts/linear_probing/01_build_dataset.py
python scripts/linear_probing/02_extract_features.py
python scripts/linear_probing/03_linear_probe.py
python scripts/linear_probing/04_plot_probe.py       # Fig. 4 and Fig. 9
```

The figures go to `results/linear_probing/figures/`. The settings are in `scripts/linear_probing/configs/`.

### Gaussian mixture (Fig. 2 and Fig. 10)

```bash
python -m gmm.train      # theta_0
python -m gmm.collapse   # The self-consuming loop, with the four forget-set selection rules
python -m gmm.plot       # Fig. 2 and Fig. 10
```

The outputs go to `outputs/gmm/`. The paper's figures were made with PyTorch 2.14.0: with the 2.12 of `uv sync`, two panels differ.

## Repository structure

```
├── pyproject.toml, uv.lock         # One environment for the four experiments.
├── data/                           # The MMA-Diffusion, P4D, Ring-A-Bell and I2P prompts.
├── src/
│   ├── cerode/                     # Our method: training and evaluation.
│   │   ├── collapse.py             # Algorithm 1: the generation loop, the retain set, the loss of Eq. 4.
│   │   ├── forget_set.py           # The forget set of a generation: Eq. 7 to 10.
│   │   ├── llavaguard.py           # The classifier of nudity erasure.
│   │   ├── evaluate.py             # The models and the probes of Tab. 1 and Tab. 2, and the results table.
│   │   ├── attacks/                # UnlearnDiffAtk and RECALL (Sec. A.4), and plain generation.
│   │   ├── prompts.py              # The prompt sets of the evaluation.
│   │   ├── quality.py              # COCO-10k FID and CLIP score.
│   │   ├── nudenet.py              # The NudeNet detector, used by the evaluation and by the two probing analyses.
│   │   ├── sd.py                   # Stable Diffusion helpers: seeding, precision, generation, VAE.
│   │   ├── paths.py                # Where everything is read and written.
│   │   ├── download.py             # Fills the cache: models and the datasets not in `data/`.
│   │   └── third_party/            # The Inception network of the FID.
│   ├── in_context_probing/         # Sampling (completion, inpainting, noisy DDIM), the judge, tables.
│   ├── linear_probing/             # The probe dataset, feature extraction, the linear probe and its bootstrap.
│   └── gmm/                        # The Gaussian mixture: train.py, collapse.py, plot.py.
├── scripts/
│   ├── in_context_probing/         # The steps 01 to 04 and their configs.
│   └── linear_probing/             # The steps 01 to 04 and their configs.
└── results/                        # What the analyses write. The figures of the linear probe are tracked.
```

