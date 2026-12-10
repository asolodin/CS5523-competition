# EXP16: review-pair similarity

For each user–business pair, form $S=UB^\mathsf{T}$ from all of the user's reviews and all reviews of the target business. The embeddings are normalized, so entries are cosine similarities. For source review $i$, subtract the distance between its business's category-cluster center $c_i$ and the target business's center $c_t$:

$$s_{ij}=u_i\cdot b_j - 0.4\lVert c_i-c_t\rVert_2.$$

If the source category is missing, use the median distance between cluster centers. If the target category is missing, use no penalty.

Match reviews within rating groups $\{1,2\}$, $\{3,4\}$ and $\{5\}$, excluding a review paired with itself. Select the top 2.5% of pairs across each group, rounding up. Deduplicate the selected business reviews, retaining each one's highest score.

For selected business reviews $i$, clip their scores $w_i$ to $[0,1]$ and use their ratings $r_i$:

$$
\hat r_{\mathrm{pool}}=\frac{\sum_i w_i r_i}{\sum_i w_i},\quad
\alpha=\frac{\sum_i w_i}{n+5},\quad
\hat r=\alpha\hat r_{\mathrm{pool}}+(1-\alpha)\hat r_{\mathrm{EXP0}}.
$$

An empty or zero-weight pool uses EXP0. Variable-sized matrices are padded and multiplied in batches on CUDA when available; CPU is supported. Review vectors use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2); business categories use [E-means](https://e-means.github.io/#citing-this-work) clusters.

The selected review IDs, raw similarities, and adjusted scores can be saved with `--save-matches`.

| Validation | RMSE | RMSE_125 |
|---|---:|---:|
| EXP16 | 0.726461 | 1.012291 |
| EXP0 | 0.747060 | 1.061582 |
