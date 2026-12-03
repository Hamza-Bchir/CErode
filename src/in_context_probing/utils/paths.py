from cerode import paths

CONFIGS = paths.ROOT / "scripts" / "in_context_probing" / "configs"
MODELS = paths.CHECKPOINTS  # SD v1.4, the unlearned models and NudeNet.
PROMPTS = paths.DATA / "i2p" / "i2p_benchmark.csv"
GENERATIONS = paths.CACHE / "in_context_probing" / "generations"
RESULTS = paths.RESULTS / "in_context_probing"
