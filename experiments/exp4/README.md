# EXP4: EXP1, EXP3, and EXP10 blend

$$
\hat r_{ub} =
\begin{cases}
r^{\text{last}}_{ub} & \text{if the pair occurs in training},\\
w_{g,1}\hat r^{(1)}_{ub} + w_{g,3}\hat r^{(3)}_{ub} + w_{g,10}\hat r^{(10)}_{ub} & \text{otherwise}.
\end{cases}
$$

$r^{\text{last}}_{ub}$ is the rating with the highest training review ID. The weights are selected by EXP1's neighbor count.

| Neighbors | EXP1 | EXP3 | EXP10 |
|---|---:|---:|---:|
| 0–3 | 0.097728 | 0.871039 | 0.031233 |
| 4–9 | 0.198988 | 0.778109 | 0.022904 |
| 10 | 0.251355 | 0.683503 | 0.065142 |

The weights minimize squared error on 32,360 training-holdout pairs. Their labels come from training reviews.

| Validation pairs | RMSE | RMSE_125 |
|---|---:|---:|
| 31,492 | 0.688840 | 0.911140 |
