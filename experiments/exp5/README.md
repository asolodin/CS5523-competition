# EXP5: similar-business ratings

$$
\operatorname{score}(b)=0.9\,\operatorname{similarity}(b)+0.1\,\mathbf 1[b\in R_u]
$$

$$
\operatorname{similarity}=0.4\,N+0.4\,C+0.2\,A,\qquad
\hat r=\frac{\sum_{b\in B_{10}}\operatorname{score}(b)\,r_b}{\sum_{b\in B_{10}}\operatorname{score}(b)}.
$$

$N$ is normalized name BM25 plus a 0.5 exact-name boost, capped at 1. $C$ is the equal-weight mean of normalized category BM25 and category-embedding cosine similarity. $A$ is the fraction of jointly known attribute values that agree. The similarity weights are renormalized when components are unavailable.

$R_u$ contains the user's rated businesses. $r_b$ is the user's latest training review in file order, or the provided business stars when the user has not rated the business. The target business is eligible.

The shared review index is grouped by business. BM25 statistics therefore reflect review documents, and businesses without a training review are absent from search results.
