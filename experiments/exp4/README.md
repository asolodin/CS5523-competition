# EXP4: EXP1, EXP3, and EXP10 selector

```mermaid
flowchart LR
    U[User vector · 36] --> C[Concatenate]
    B[Business vector · 1,418] --> C
    P[EXP1, EXP3, EXP10 predictions] --> C
    C --> H1[Dense 256 · ReLU]
    H1 --> H2[Dense 128 · ReLU]
    H2 --> H3[Dense 64 · ReLU]
    H3 --> W[Softmax · 3 weights]
    W --> R[Weighted prediction]
    P --> R
```

$$
\hat r_{ub} = \operatorname{clip}_{[1,5]}\!\left(
\begin{cases}
 r_{ub}^{\mathrm{shortcut}} & \text{if the pair occurs in training},\\
\sum_{i\in\{1,3,10\}} w_i\hat r^{(i)}_{ub} & \text{otherwise}.
\end{cases}
\right)
$$

For a pair with multiple training reviews, $r_{ub}^{\mathrm{shortcut}}=0.8\,r_{\mathrm{last}}+0.2\,\bar r_{\mathrm{older}}$, where last is by training-file order. A single review supplies its rating directly. The weight was selected after comparing validation results.

The inputs use EXP3's full-training-history features, excluding the target pair. The selector trains on 32,360 holdout pairs. It selects the epoch using a random 20% internal split, then refits on all holdout pairs. Training uses Adam, learning rate 0.0003, batch size 512, and batch RMSE loss.

| Validation pairs | RMSE | RMSE_125 |
|---:|---:|---:|
| 31,492 | 0.665893 | 0.866769 |
