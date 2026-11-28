# EXP0: user mean and business stars baseline

$$
\hat r_{ub} =
\begin{cases}
0.75\,\bar r_u + 0.25\,s_b & \text{if } \bar r_u \text{ and } s_b \text{ exist},\\
\bar r_u & \text{if } \bar r_u \text{ exists and } s_b \text{ does not},\\
s_b & \text{if } \bar r_u \text{ does not exist and } s_b \text{ exists},\\
\bar r_b & \text{if } \bar r_u, s_b \text{ do not exist and } \bar r_b \text{ exists},\\
\bar r & \text{otherwise}.
\end{cases}
$$

Here $\bar r_u$, $\bar r_b$, and $\bar r$ are the user, business, and global means over training reviews; repeated reviews each contribute once. $s_b$ is the provided business star rating, which may reflect reviews outside the training split. Predictions are not rounded. The weights were compared on validation data.

## Evaluation on the Validation Set

RMSE is the square root of the mean squared error. RMSE_125 uses only ratings of 1, 2 or 5.

| Dataset | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Validation | 31,492 | 0.747060 | 1.061582 |

All validation pairs used the blend.
