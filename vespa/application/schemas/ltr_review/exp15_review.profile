rank-profile exp15_review inherits default {
    inputs {
        query(review_vector) tensor<float>(x[384])
    }
    first-phase {
        expression: cosine_similarity(query(review_vector), attribute(review_embedding), x)
    }
}
