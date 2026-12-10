# EXP13 · User and business review profiles

A frozen Qwen3-4B-Instruct-2507 summarizes each entity's training reviews once. The user prompt asks which experiences earned praise or criticism. The business prompt asks what customers agreed or disagreed about. Business inputs also include categories and decoded attributes. [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [4-bit GGUF weights](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/1e1094e82febb22ad75c2802fc1cbc94c74f8481/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) · [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

The pilot samples 25 entities per history-length quartile on each side. Each prompt includes the complete 1–5-star histogram and up to eight training-review excerpts. Sampling includes one excerpt per observed star level and fills remaining slots randomly. The default runs eight concurrent requests with 3,072 context tokens each and up to 100 output tokens.

Run `experiments/exp13/serve.sh` in one terminal and `.venv/bin/python experiments/exp13/profile_pilot.py` in another. The script saves the profiles, their source excerpts and timings in the printed run directory. To change concurrency, set `EXP13_PARALLEL` on the server and pass the same value to `--parallel` on the pilot. Set `EXP13_CONTEXT` to change the token budget per slot.

| Concurrent profiles | Context per slot | Time for 100 users + 100 businesses | Peak server VRAM | Projected hours for all 146,488 profiles |
|---:|---:|---:|---:|---:|
| 1 | 4,096 | 315 s | 3,146 MiB | 62.6 |
| 4 | 4,096 | 177 s | 4,876 MiB | 34.5 |
| 8 | 3,072 | 155 s | 6,028 MiB | 29.9 |

At eight-way concurrency on the RTX 3050, 100 user profiles took 71.0 seconds and 100 business profiles took 82.8 seconds. Applying those rates to the training holdout gives 7.2 hours for 22,751 users and 11,948 businesses. Caching their profiles brings cumulative generation time through validation to an estimated 9.5 hours. History lengths and other GPU workloads affect these estimates.

All 200 batched profiles contained text. Two reached the output cap. A spot check found the user prompt could describe a complaint in a four-star review as a reason for a low rating, even for a user who gave only four and five stars.

### Colab profile generation

The standalone notebook loads the pinned Qwen weights directly with Transformers and calls `model.generate()` on batches. It uses FP16 on larger GPUs, NF4 on smaller GPUs, and bfloat16 on CPU. Its prompt explicitly distinguishes complaints in four-star reviews from low ratings. [Colab notebook](generate_profiles.ipynb) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

Set a Colab `HF_TOKEN` secret with dataset write access and run all cells. The notebook reads the uploaded training split and business metadata from `MyDrive/CS5523`. Scope `holdout` selects the 34,699 entities in the training holdout, and `all` selects all 146,488 entities. Both use the same training reviews and reuse completed Drive checkpoints for the same inputs, recipe and precision. The final cell publishes a private dataset named `<account>/cs5523-exp13-profiles-<scope>` with `users` and `businesses` splits keyed by original ID. [Hugging Face dataset configuration](https://huggingface.co/docs/hub/datasets-manual-configuration)

### Rating predictor

$$
e_i=\operatorname{MiniLM}(P_i),\qquad
\hat r_{ub}=\operatorname{clip}_{[1,5]}\bigl(b_{ub}+\operatorname{MLP}([e_u,e_b,x_u,x_b])\bigr).
$$

Each profile $P_i$ produces a frozen, unit-normalized 384-dimensional embedding. The engineered inputs $x_u$ (36 values) and $x_b$ (1,418 values) follow the EXP3 feature definitions, with history statistics excluding the target pair. The head has two ReLU layers of widths 128 and 64 with dropout 0.2. The combined and numeric-only heads learn a correction to $b_{ub}=0.75\bar r_u+0.25s_b$, using the user's training mean and the supplied business stars. The text-only head uses the training-sample mean as its intercept. [MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

The pilot samples 8,192 distinct pairs uniformly from the 97.5% training partition (seed 42). It fits all three heads on every training pair between those sampled users and businesses, using the last training-file rating per pair. The fixed summaries can include a training target's own review. Training IDs are selected before looking up cached profiles. The 2.5% training holdout is reserved for fitting the EXP4 blend.

The overnight run trained on 129,484 pairs from 7,269 users and 5,420 businesses. It evaluated 31,492 validation pairs, including 12,531 with ratings of 1, 2, or 5.

| Predictor inputs | Validation RMSE | RMSE_125 |
|---|---:|---:|
| Profile embeddings | 0.863452 | 1.234079 |
| Engineered vectors | **0.738540** | **0.996784** |
| Profile embeddings and engineered vectors | 0.742993 | 1.010067 |

Both EXP4 variants refit weights on the same 32,360 training-holdout pairs and use the existing latest-review shortcut.

| EXP4 configuration | Validation RMSE | RMSE_125 |
|---|---:|---:|
| EXP1 + EXP3 + EXP10 | **0.688840** | **0.911140** |
| Add EXP13 engineered vectors | 0.689858 | 0.920768 |
| Add EXP13 profile embeddings and engineered vectors | 0.692055 | 0.927049 |

The original blend scored best on both metrics. [Recorded predictions, scores, and blend weights](results/run-20261128-overnight/)
