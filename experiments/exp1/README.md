# EXP1: business similarity

$$
\hat r_{ub}=\frac{\sum_{i\in N_u(b)}\rho_{bi}\,r_{ui}}
{\sum_{i\in N_u(b)}|\rho_{bi}|}
$$

$N_u(b)$ contains up to 10 positively correlated businesses rated by $u$, each with at least 3 co-raters with $b$. $\rho_{bi}$ is their Pearson correlation, rounded to three decimals; $r_{ui}$ is the latest review rating by date, with file order breaking ties. The target business is excluded from its own neighborhood. Predictions are rounded to one decimal.

If no usable neighbors exist, use the user's mean rating. For a user with no ratings, use the business mean, then the global mean. Means use one latest rating per user–business pair.

`predict_one(model, user_id, business_id)` returns the rating, selected and eligible neighbor counts, the neighbors, their mean co-rater count, and their similarity-weighted rating standard deviation. Construct `model` with `Exp1(database)` from `experiments.exp1.run`.

## Evaluation on the Validation Set

| Dataset | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Validation | 31,492 | 0.780524 | 1.019796 |

EXP1 has higher overall RMSE than EXP0 (0.747060) but lower RMSE_125 (1.061582). For the 6,138 pairs with 1–3 neighbors, EXP1's RMSE is 1.055 versus 0.936 for EXP0. EXP1 performs worse on 4-star ratings and better on 1-, 2-, and 5-star ratings. About 52% of selected neighbor occurrences have only 3–5 co-raters.
