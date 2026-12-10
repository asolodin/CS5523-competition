# Project setup

Create an isolated Python environment in the project root and install the dependencies.

```bash
/usr/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The requirements install this project in editable mode, so imports resolve when scripts are run directly. Select `.venv/bin/python` as the project interpreter in PyCharm. Use that interpreter to run the scripts and tests.

```bash
.venv/bin/python -m unittest discover -s test
```

The PyTorch package supports NVIDIA CUDA. EXP3 automatically uses the CPU when CUDA is unavailable.

## Data and model setup

Configure inputs, the pinned split, store paths, model settings and the public Drive folder in [setup.toml](setup.toml). Run with this project's environment:

```bash
.venv/bin/python -m src.setup_data
.venv/bin/python -m src.setup
```

The second command also prepares missing data stores. EXP0, EXP1 and EXP16 have no learned model weights; EXP3 and EXP10 are trained on the configured training split, and EXP4 on its training-derived holdout. The scripts do not load a Vespa index. EXP16 uses locally generated review embeddings and business clusters.

Each stage checks the configured local store and then the public Drive cache before building. Versioned manifests record the split, inputs, code, settings, dependencies and package versions; each archived file has a SHA-256 checksum. Existing untracked or incompatible stores are preserved. Use `--offline` to skip Drive checks. Each experiment has its own `[settings.expN]` section. Set its `device` to `auto`, `cpu`, or `cuda`; auto falls back to CPU. Split-reference generation has its own `[settings.split]` section.

The published cache was created with Python 3.13.12. A different Python version or dependency version changes the cache keys and may require rebuilding artifacts.

Each run prints a JSON upload list containing the archives and manifests to upload to the configured Drive folder, and a JSON file containing resolved store paths and inference commands. The scripts do not upload files automatically. Published archives and their manifests must both be in the folder. The checksums detect corruption and mismatched versions; they do not authenticate a publisher.
