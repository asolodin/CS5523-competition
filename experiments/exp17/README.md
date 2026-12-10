# EXP17: neighbor-aware linear selector

For EXP1, EXP3, EXP10 and EXP16 predictions, let

$$x=(1,\hat r_1,\hat r_3,\hat r_{10},\hat r_{16},n,\log(1+\bar c),\sigma_r),$$

where $n$ is EXP1's neighbor count, $\bar c$ is their mean co-rater count, and $\sigma_r$ is their similarity-weighted rating standard deviation. EXP1 uses at most 10 neighbors with at least 3 co-raters. Separate coefficients are fitted for $n=0\!\ldots\!3$, $4\!\ldots\!9$, and $10$:

$$\beta_g=\arg\min_\beta\sum_{i\in g}w(r_i)(x_i\beta-r_i)^2,\qquad
w(1)=w(2)=3,\;w(3)=w(4)=1,\;w(5)=2.$$

Predictions are clamped to 1–5. Pairs in training use the last review in file order, weighted 80/20 with the mean of earlier reviews when present. The coefficients are trained on the training-derived holdout.

EXP16 uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [E-means](https://e-means.github.io/#citing-this-work).

| Dataset | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Validation | 31,492 | 0.680452 | 0.862778 |
