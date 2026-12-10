# Data and model setup

Configure inputs, the pinned split, store paths, model settings and the public Drive folder in [setup.toml](setup.toml). Run with this project's environment:

```bash
.venv/bin/python -m src.setup_data
.venv/bin/python -m src.train_models
```

The second command also prepares missing data stores. EXP0, EXP1 and EXP16 have no learned model weights; EXP3 and EXP10 are trained on the configured training split, and EXP4 on its training-derived holdout. The scripts do not load a Vespa index. EXP16 uses locally generated review embeddings and business clusters.

Each stage checks the configured local store and then the public Drive cache before building. Versioned manifests record the split, inputs, code, settings, dependencies and package versions; each archived file has a SHA-256 checksum. Existing untracked or incompatible stores are preserved. Use `--offline` to skip Drive checks. Each experiment has its own `[settings.expN]` section. Set its `device` to `auto`, `cpu`, or `cuda`; auto falls back to CPU. Split-reference generation has its own `[settings.split]` section.

Each run prints a JSON upload list containing the archives and manifests to upload to the configured Drive folder, and a JSON file containing resolved store paths and inference commands. The scripts do not upload files automatically. Published archives and their manifests must both be in the folder. The checksums detect corruption and mismatched versions; they do not authenticate a publisher.

If the pinned split is absent from both local storage and the cache, the validation-matched split generator requires the matching date-reference file via `--date-reference PATH` or `COMPETITION_DATE_REFERENCE`. Its checksum and the expected split checksums are pinned in the config. Generated split files that do not match are preserved for inspection and are not used. Validation examples or labels do not enter model training.
