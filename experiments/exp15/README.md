# EXP15: category-specific review similarity

For each target user–business pair, select the user's training reviews of businesses in the target business's EXP14 category cluster. If there are more than 10, select up to 10 in round-robin order across ratings 1, 5, 2, 4, and 3, preferring the latest file-order review within each rating.

```mermaid
flowchart LR
    T[Target user and business] --> C[Target business cluster]
    C --> H[User's reviews in cluster]
    H -- No reviews --> N[Next closest cluster<br/>up to three clusters total]
    N --> H
    N -- No reviews --> A[All user reviews]
    H --> R[Up to 10 reviews<br/>across ratings]
    A --> V[Search target-business reviews<br/>within rating group]
    R --> V
    V --> M[Top 10% per source review<br/>deduplicated pool]
    M --> P[Weighted pool prediction<br/>blended with EXP0]
```

If the target cluster contains no user reviews, check the next two closest clusters in order and use the first that has reviews. Clusters are ordered by Euclidean distance from the target business's category embedding to each cluster center. If none of the three clusters has reviews, or the business lacks a category embedding, use all of the user's training reviews. Expansion depends on the availability of source reviews, not on whether the resulting pool is empty.

For each source review, search the target business's training reviews in the same rating group: 1–2, 3–4, or 5. Rank by cosine similarity and retain the top 10%, rounded up. The source review itself is excluded; there is no similarity cutoff. Target reviews are deduplicated by review ID, retaining scores from every source review. The search uses the existing review vectors and does not require an additional vector index.

For each distinct target review $i$, let $w_i$ be its highest cosine similarity to a source review, clipped to $[0,1]$. Cosine distance is $1-s$. Let $r_i$ be its rating and $n$ the number of distinct reviews:

$$
\hat r_{\mathrm{pool}}=\frac{\sum_i w_i r_i}{\sum_i w_i},\qquad
\alpha=\frac{\sum_i w_i}{n+\lambda},\qquad
\hat r=\alpha\hat r_{\mathrm{pool}}+(1-\alpha)\hat r_{\mathrm{EXP0}}.
$$

The initial $\lambda$ is 5 and is configurable with `--shrinkage`. An empty pool or zero total weight uses EXP0. Ratings are not rounded.

An optional [LightGBM](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html) model learns a correction to EXP0 from the training holdout:

$$
\hat r=\hat r_{\mathrm{EXP0}}+f(\text{pool and source statistics}).
$$

The features include the EXP0 and heuristic predictions, pool size and confidence, source history, and, for each rating, review counts, similarity summaries, and supporting-source counts. Tree count is selected using an internal split of the training data, then the model is fitted on all its training pairs. The validation set is used only for evaluation.

When training on pairs present in the review index, `--exclude-target-pair` removes their reviews from the source history, search results, and user mean. The full-training run uses the last review in file order as each pair's label.

Reviews use the same normalized mean of normalized 126-token chunk embeddings as EXP6. Business clusters are the 64 E-means clusters from EXP14. [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [E-means](https://e-means.github.io/#citing-this-work) · [Vespa cosine ranking](https://docs.vespa.ai/en/reference/ranking/rank-features.html)

Validation uses 1,000 pairs sampled uniformly without replacement, seed 42.

| Model | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| EXP15, direct | 1,000 | 0.758577 | 1.058151 |
| EXP15, LightGBM | 1,000 | 0.763435 | 1.096800 |
| EXP15, LightGBM, 15 leaves | 1,000 | 0.763260 | 1.096111 |
| EXP15, LightGBM, 7 leaves | 1,000 | 0.764810 | 1.100590 |
| EXP0 | 1,000 | 0.765319 | 1.103394 |

The previous two-hop run stopped after 440 pairs. On those same 440 pairs, direct search scored 0.763457 RMSE and 1.053111 RMSE_125; two-hop scored 0.773963 and 1.077726. These completed batches are not necessarily representative of the full random sample.

[Direct results](results/run-20261129T024911Z-4bf57e7e/results.json) · [Previous two-hop results](results/run-20261129T024546Z-933203da/results.json)
