# EXP3: MLP rating prediction

```mermaid
flowchart LR
    U[User vector<br/>36 values] --> C[Concatenate<br/>1,454 values]
    B[Business vector<br/>1,418 values] --> C
    C --> H1[Dense · 256<br/>ReLU]
    H1 --> H2[Dense · 128<br/>ReLU]
    H2 --> H3[Dense · 64<br/>ReLU]
    H3 --> R[Predicted rating<br/>1 value]
```

Training uses batch RMSE for 20 epochs. Predictions are not rounded.

The input vectors are

$$
x_u = [\text{user metadata}_{24},\ h_u{}_{12}], \qquad
x_b = [\text{attributes}_{250},\ \text{categories}_{1154},\ h_b{}_{12},\ s_b,\ m_b].
$$

The 24 user metadata values, decoded from bfloat16 into float32, are review count; account start year offset from 2000, month, day, hour, minute, and second; useful, funny, and cool votes; friend count; fans; average stars; and compliment counts for hot, more, profile, cute, list, note, plain, cool, funny, writer, and photos, in that order.

Each of the 81 attributes contributes one indicator for each observed value code, including missing. Exactly one indicator is set per attribute. Dimensions follow database order and codes are sorted within each dimension. Category indicators are 1 for present categories and 0 otherwise, ordered by category name.

The supplied business rating $s_b$ and missing indicator $m_b$ are encoded as

$$
(s_b, m_b) =
\begin{cases}
(\text{business stars}, 0) & \text{when stars are available},\\
(0, 1) & \text{otherwise}.
\end{cases}
$$

For either user or business, the history vector is

$$
h = [n,\ \mu,\ \sigma,\ p_1,\ p_2,\ p_3,\ p_4,\ p_5,\ n_{10},\ \mu_{10},\ p_{\leq 2,10},\ \mu_{10}-\mu].
$$

Here $n$, $\mu$, $\sigma$, and $p_k$ are the review count, mean, population standard deviation, and fraction rated $k$. The subscript 10 uses the most recent 10 reviews. $p_{\leq 2,10}$ is their fraction rated 1 or 2.

For each training review, history includes strictly earlier training reviews. Reviews sharing a timestamp enter history together after their features are computed. All reviews of the target user–business pair are excluded. For evaluation, history uses the available training reviews with the target pair excluded. Empty history produces zeroes before normalization.

The user metadata, history features, business stars, and missing indicator are standardized per column using training-review means $m$ and population standard deviations $s$.

$$
x_{\text{standardized}} = \frac{x-m}{s}, \qquad s=1\ \text{for constant columns}.
$$

Attribute and category indicators remain 0 or 1. The supplied user features and business stars may reflect reviews outside the training split. The cache metadata records feature names and category and attribute ordering. The model checkpoint stores that metadata and the normalization values.

| Dataset | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Validation | 31,492 | 0.750017 | 0.992112 |
