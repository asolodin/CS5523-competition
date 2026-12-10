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

During training, each target review supplies its rating. For its user–business pair, Vespa retrieves up to 50 candidate reviews and excludes reviews of that pair. Each candidate's relevance depends on the absolute difference between its rating and the target rating.

| Rating difference | Relevance | LambdaMART gain |
|---:|---:|---:|
| 0 | 4 | 16 |
| 1 | 3 | 15 |
| 2 | 2 | 12 |
| 3 | 1 | 7 |
| 4 | 0 | 0 |

Candidates with the same rating receive the same relevance. Training provides no preference between them based on which review is more semantically similar. Across training pairs, the model learns how candidate features relate to rating agreement. At prediction time, it ranks the retrieved reviews and returns the top review's rating.

## Ranking features

A candidate is a retrieved review. Its reviewer and business are the candidate user and candidate business. Target histories exclude all reviews of the target user–business pair. Candidate histories use indexed training statistics; when the candidate user or business matches the target, the corresponding target history is used.

| Feature | Description |
|---|---|
| `name_score` | Normalized BM25 match between the target name and candidate business name. |
| `exact_name` | Whether the candidate business name matches the target name after trimming and case folding. |
| `category_text` | Normalized BM25 match between target and candidate business categories. |
| `category_similarity` | Dot product of the target and candidate category embeddings. |
| `attribute_overlap` | Number of business attributes known for both businesses. |
| `attribute_similarity` | Fraction of jointly known business attributes with matching values. |
| `same_user` | Whether the candidate reviewer is the target user. |
| `same_business` | Whether the candidate business is the target business. |
| `review_stars` | Candidate review's rating. |
| `review_id` | Candidate review's numeric ID in training-file order. |
| `review_day` | Candidate review date as days since 1970-01-01. |
| `review_useful` | Useful votes for the candidate review. |
| `review_funny` | Funny votes for the candidate review. |
| `review_cool` | Cool votes for the candidate review. |
| `business_stars` | Supplied star rating of the candidate business. |
| `is_open` | Candidate business open status. |
| `friend_count` | Number of friends listed for the candidate reviewer. |
| `target_user_count` | Target user's training-review count. |
| `target_user_mean` | Target user's mean training rating. |
| `target_business_count` | Target business's training-review count. |
| `target_business_mean` | Target business's mean training rating. |
| `reviewer_count` | Candidate reviewer's training-review count. |
| `reviewer_mean` | Candidate reviewer's mean training rating. |
| `candidate_business_count` | Candidate business's training-review count. |
| `candidate_business_mean` | Candidate business's mean training rating. |
| `user_text_similarity` | Dot product of the target user's mean review embedding and candidate review embedding. |
| `user_hist_similarity` | Cosine similarity between the target user's and candidate reviewer's five-rating histograms. |
| `business_hist_similarity` | Cosine similarity between the target and candidate businesses' five-rating histograms. |
| `user_star_1` | Fraction of the target user's reviews rated 1 star. |
| `user_star_2` | Fraction of the target user's reviews rated 2 stars. |
| `user_star_3` | Fraction of the target user's reviews rated 3 stars. |
| `user_star_4` | Fraction of the target user's reviews rated 4 stars. |
| `user_star_5` | Fraction of the target user's reviews rated 5 stars. |
| `business_star_1` | Fraction of the target business's reviews rated 1 star. |
| `business_star_2` | Fraction of the target business's reviews rated 2 stars. |
| `business_star_3` | Fraction of the target business's reviews rated 3 stars. |
| `business_star_4` | Fraction of the target business's reviews rated 4 stars. |
| `business_star_5` | Fraction of the target business's reviews rated 5 stars. |

Vespa can return no candidates when no remaining review matches the target user, business, business name, or categories after target-pair reviews are excluded. In that case, the prediction is the user's training mean, the business training mean, or the global training mean, in that order, excluding the target pair. Search errors are reported as errors. All 31,492 validation pairs had candidates, so the fallback was not used.

| Validation pairs | RMSE | RMSE_125 |
|---:|---:|---:|
| 31,492 | 0.793066 | 1.044039 |
