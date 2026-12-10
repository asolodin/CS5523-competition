# EXP7: learned user and business vectors

Reference: Yehuda Koren, Robert Bell, and Chris Volinsky, [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263), 2009.

$$
\hat r_{ub} = \bar r + a_u + b_b + \mathbf{p}_u^\mathsf{T}\mathbf{q}_b
$$

The global mean $\bar r$ is computed from training reviews. The user bias $a_u$ captures how a user's ratings tend to differ from that mean. The business bias $b_b$ captures the corresponding tendency for a business.

Each user and business also has a learned 256-dimensional vector. Their dot product measures the interaction between that user and business, allowing the prediction to reflect how the user's preferences align with the business. The vector dimensions are learned from ratings and have no assigned meanings.

The vectors start with small random values, and the biases start at zero. For each batch of training reviews, the model looks up the corresponding user and business vectors, computes their predicted ratings, and calculates the loss below. Backpropagation computes how each vector and bias contributed to that loss, and SparseAdam updates the parameters involved in the batch. The same user's vector is updated by all their reviews, and each business's vector is updated by reviews from its users. Repeating this across batches and epochs learns vectors that help predict the observed ratings.

For one review, write the prediction error as $e = \hat r_{ub} - r_{ub}$. The rating-error part of the loss pushes the vectors according to

$$
\frac{\partial e^2}{\partial \mathbf{p}_u} = 2e\mathbf{q}_b, \qquad
\frac{\partial e^2}{\partial \mathbf{q}_b} = 2e\mathbf{p}_u.
$$

The batch loss also includes the regularization term below, which discourages large vectors and biases. IDs without training reviews contribute zero vectors and biases.

$$
L = \operatorname{MSE}(\hat r, r) + 0.125\,\operatorname{mean}(\|\mathbf{p}_u\|^2 + \|\mathbf{q}_b\|^2 + a_u^2 + b_b^2)
$$

Training uses every review, 20 epochs, batches of 8,192 and SparseAdam with learning rate 0.01. Predictions are not rounded or clipped.

| Dataset | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Validation | 31,492 | 0.713535 | 0.965083 |

The regularization weight was selected by comparing validation results.
