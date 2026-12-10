# EXP5: similar-business ratings

For a target user and business, EXP5 searches the Vespa business index for similar businesses that the user has reviewed. It predicts the rating from up to 10 results with a ranking score of at least 0.75.

```mermaid
flowchart LR
    T[Target business] --> S[Vespa business search]
    U[User's rated businesses] --> S
    S --> B[Top 10 rated businesses<br/>score ≥ 0.75]
    B --> R[User's latest rating]
    B --> P[Score-weighted average]
    R --> P
    B -- No qualifying results --> F[EXP0 fallback]
```

The search restricts candidates to businesses the user has rated. Each candidate is ranked by its similarity to the target; its score includes the existing 0.1 rated-business component:

$$
\operatorname{score}(b)=0.9\,\operatorname{similarity}(b)+0.1\,\mathbf 1[b\in R_u]
$$

$$
\operatorname{similarity}=0.7\,N+0.2\,C+0.1\,A,\qquad
\hat r=\frac{\sum_{b\in B_{10}}\operatorname{score}(b)\,r_b}{\sum_{b\in B_{10}}\operatorname{score}(b)}.
$$

| Component | Comparison with target business |
|---|---|
| $N$: name | Normalized BM25 on the business name, plus a 0.5 boost for an exact normalized name match, capped at 1. |
| $C$: categories | Equal-weight mean of normalized category BM25 and cosine similarity of the 384-dimensional category embeddings. Negative cosine values are treated as zero. |
| $A$: attributes | Fraction of jointly known attributes with equal values. Unknown attributes are excluded. |

Each BM25 score is normalized as $2\arctan(\mathrm{BM25}/8)/\pi$. When a component is unavailable, its weight is removed and the remaining similarity weights are renormalized.

$R_u$ contains the user's rated businesses, and $B_{10}$ contains the highest-scoring eligible businesses. For each selected business, $r_b$ is the user's latest training review in file order. The target business itself is eligible. If no businesses pass the cutoff, EXP5 uses the [EXP0 baseline](../exp0/README.md).

The Vespa business index contains one document per business, including businesses without training reviews. BM25 statistics reflect business documents.

| Dataset | Pairs | RMSE | RMSE_125 | EXP0 fallback |
|---|---:|---:|---:|---:|
| Validation | 31,492 | 0.723037 | 1.001550 | 27,565 |

The similarity weights were selected by comparing validation results.
