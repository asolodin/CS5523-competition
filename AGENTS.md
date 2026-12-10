# Project rules

## Data and training

- `data/` contains only the provided project data. Treat it as read-only.
- Never put code, generated data, inferred data, caches, or other outputs in `data/`.
- Train models using only the provided training inputs and splits derived from them.
- Do not use validation examples or labels as training examples or to fit model parameters or feature preprocessing.
- Validation-set statistics may guide experiment design, hyperparameter selection, and training-split sampling. Training and holdout examples must come from the provided training data.
- Derive selector-training examples and internal holdouts from training data. Keep naturally overlapping training and evaluation pairs without treating them specially based on their evaluation-set membership.

## Layout

All paths below are relative to this project root, including `tmp/`.

| Directory | Contents |
| --- | --- |
| `data/` | Provided project data only |
| `tmp/data/` | Generated or temporary input data |
| `tmp/evaluation/` | Evaluation results |
| `tmp/artifacts/` | Model checkpoints, arrays, plots, caches, and other generated artifacts |
| `tmp/scripts/` | Temporary or dynamically generated code |
| `tmp/sqlite/` | Generated SQLite databases and their journal files |
| `tmp/vespa/` | Generated Vespa packages, deployment state, and runtime data |
| `tmp/scratch/` | Temporary experiment runs and scratch work |
| `experiments/exp1/`, `experiments/exp2/`, etc. | Experiment-specific maintained scripts and documentation |
| `experiments/expN/results/` | Results explicitly selected for the experiment |
| `src/` | Shared, maintained project code |
| `test/` | Tests |

- By default, write experiment outputs under `tmp/scratch/expN/`. EXP0, EXP1, EXP3, EXP4, and EXP10 default to `tmp/evaluation/expN/`. When explicitly recording results, write them under `experiments/expN/results/`.
- Experiments must be runnable repeatedly with the same arguments. Preserve earlier outputs in separate run directories and print each run's output location.
- Keep test fixtures generated during execution under `tmp/`; do not write them into `data/` or `test/`.
- Route runtime caches and logs into `tmp/` as well.
- Scripts must create the directories they need, including missing parent directories, before writing outputs. Use `Path.mkdir(parents=True, exist_ok=True)` or its equivalent; do not rely on the initial directory setup.
- Only `data/`, `src/`, and `test/` may be assumed to exist. Do not automatically create these three directories.
- Creating directories must not overwrite existing files or silently reuse incompatible run artifacts.

## Working style

- Use this project's `.venv` and its declared dependencies for Python work. The earlier project is reference material only; do not run its code or use its environment or setup for this project.
- Experiments must not depend on other experiments. Place shared code in `src/`.
- Prioritize correctness and easy-to-read code. Performance is secondary.
- Keep validation and defensive checks separate from the main computation flow.
- Change code only when requested. Keep experiment-specific choices in experiment modules rather than modifying shared code for individual runs.
- Use `experiments/exp0/README.md` as the model for concise experiment READMEs. Include only the essential experiment-specific approach and results; leave general setup and shared instructions for the overall repository README.
- When an experiment uses an idea from an external source, cite that source in the experiment's README.
- Preserve existing files and useful caches unless removal is requested.
