# EXP6 · Review learning to rank

```mermaid
flowchart LR
    A[User and business] --> B[Retrieve up to 50 reviews]
    B --> C[38 ranking features]
    C --> D[LambdaMART]
    D --> E[Top review's stars]
```

Candidate retrieval uses business-name and category BM25. The query also matches the user's and business's reviews. All reviews of the target pair are excluded.

$$
\operatorname{relevance}(r, t)=4-|r_{\mathrm{stars}}-t_{\mathrm{stars}}|
$$

LambdaMART uses gains $[0,7,12,15,16]$, 200 trees, 31 leaves, and a learning rate of 0.05. Its features include user and business rating histories, business name, category and attribute similarity, and similarity between the review text and the user's mean review embedding. Review embeddings are the normalized mean of normalized 126-token MiniLM chunk embeddings. The user profile excludes the target pair.

When no candidate is found, the prediction is the user's training mean, the business training mean, or the global training mean, in that order, excluding the target pair.

| Validation pairs | RMSE | RMSE_125 |
|---:|---:|---:|
| 31,492 | 0.793066 | 1.044039 |
