# EXP14: business category clusters

Cluster each business's normalized, 384-dimensional category-text embedding with E-means. Businesses without category text have no cluster. The same embedding model is used by Vespa. [E-means](https://e-means.github.io/#citing-this-work) · [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

For each candidate count $k$, compute the mean squared Euclidean distance $D_k$ to the nearest center. Select the largest vertical distance from the line between the endpoints, with both axes scaled to $[0,1]$ and a linear $k$ axis.

$$
k^* = \operatorname*{argmax}_k\left(\frac{D_{\min k}-D_k}{D_{\min k}-D_{\max k}} - \frac{k-\min k}{\max k-\min k}\right).
$$

| Clusters | Mean squared distance |
|---:|---:|
| 2 | 0.522080 |
| 4 | 0.476205 |
| 8 | 0.419199 |
| 16 | 0.362709 |
| 32 | 0.303944 |
| **64** | **0.249516** |
| 128 | 0.199584 |
| 256 | 0.155206 |
| 512 | 0.114890 |

The selected 64 clusters contain 31,584 businesses. Another 22 businesses lack category embeddings. The elbow scores for 64 and 128 are close, 0.5478 and 0.5449 respectively. This selection depends on the candidate range and elbow method. Training uses five epochs and seed 42.

`encode_distances.py` produces a 64-dimensional vector $d_b$, with $d_{b,i}=\lVert e_b-c_i\rVert_2$. Rows follow `business_id_num` and columns follow center index. Businesses without category embeddings have zero-filled vectors and a false value in `has_categories.npy`.

## User vectors by business cluster

`prepare_user_vectors.py` creates one 36-dimensional vector for each user–cluster pair with training reviews. The fields follow EXP3's 24 user features and 12 rating-history features. Review count, average stars, useful, funny, cool, and all 12 history features use reviews in that cluster. Account date, friends, fans, and compliments use the supplied user-wide values. Recent statistics use the 10 latest reviews by date, with review ID breaking ties. Values are unnormalized.

The cache stores `vectors.npy`, corresponding `user_ids.npy` and `cluster_ids.npy`, and `user_offsets.npy` for lookup. `global_vectors.npy` provides the EXP3-style global vector when the user has no reviews in a cluster. The current cache has 820,858 user–cluster vectors; 57 training reviews have no assigned business cluster.

These vectors summarize full training histories and include any target pair. Per-example training features must instead use strictly earlier reviews and exclude the target pair. Evaluation features must also exclude the target pair.

## Rating prediction

For user $u$ and business $b$, select up to 10 businesses in $b$'s cluster that $u$ reviewed. Each neighbor must have positive Pearson correlation with $b$ and at least three co-raters. Correlations use the latest training rating per user–business pair by date, breaking ties by file order. The target business is excluded from the neighborhood.

$$
\hat r_{ub} = \frac{\sum_{i \in N_u(b)} \rho_{bi}\,r_{ui}}{\sum_{i \in N_u(b)} \rho_{bi}}.
$$

Correlations are rounded to three decimals and predictions to one decimal. If no usable neighbors exist, use the user's training mean, then the business training mean, then the global training mean. Means use one latest rating per pair. Businesses without a category embedding use the fallback.

| Validation | Pairs | RMSE | RMSE₁₂₅ | Pearson predictions |
|---|---:|---:|---:|---:|
| EXP14 | 31,492 | 0.898714 | 1.136779 | 14,867 |
| EXP1 | 31,492 | 0.780524 | 1.019796 | 30,730 |
