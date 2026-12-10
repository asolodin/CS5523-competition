# EXP8: user and business clusters from EXP10

The 256-dimensional user and business ID vectors from EXP10 are clustered separately without normalization. [E-means](https://e-means.github.io/#citing-this-work), Bessa et al., 2026, fits 100 clusters per side using five epochs.

For each training user–business pair, the review with the highest review ID supplies its rating. Let $S_{ub}$ be the mean rating of business $b$ from users in $u$'s cluster, $n_{ub}$ its count, and $C_{ub}$ the mean for the user-cluster/business-cluster pair.

$$
\hat r_{ub}=\frac{n_{ub}}{n_{ub}+10}S_{ub}+\frac{10}{n_{ub}+10}C_{ub}.
$$

If only one mean exists, it is used directly. If neither exists, the fallback is the user's training mean, then the business training mean, then the global training mean. Existing target-pair ratings are included.

| Dataset | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Validation | 31,492 | 0.894371 | 1.226817 |

The specific-business mean was available for 24,176 pairs. The cluster-pair mean was available for all pairs.
