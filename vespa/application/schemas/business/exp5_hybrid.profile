rank-profile exp5_hybrid inherits default {
    inputs {
        query(category_vector) tensor<float>(x[384])
        query(attribute_values) tensor<float>(a[81])
        query(attribute_known) tensor<float>(a[81])
        query(exact_names) tensor<float>(business{})
        query(rated_businesses) tensor<float>(business{})
        query(name_present): 0
        query(category_present): 0
        query(name_weight): 0.7
        query(category_weight): 0.2
        query(attribute_weight): 0.1
        query(category_text_share): 0.5
        query(exact_name_boost): 0.5
    }
    function name_similarity() {
        expression: min(1, 2 * atan(bm25(business_name) / 8) / 3.141592653589793 + query(exact_name_boost) * sum(tensorFromLabels(attribute(business_id_num), business) * query(exact_names)))
    }
    function category_available() {
        expression: if(query(category_present) > 0 && sum(attribute(category_embedding) * attribute(category_embedding)) > 0, 1, 0)
    }
    function category_similarity() {
        expression: if(category_available() > 0, max(0, cosine_similarity(query(category_vector), attribute(category_embedding), x)), 0)
    }
    function hybrid_category() {
        expression: query(category_text_share) * 2 * atan(bm25(business_categories) / 8) / 3.141592653589793 + (1 - query(category_text_share)) * category_similarity()
    }
    function attribute_overlap() {
        expression: sum(query(attribute_known) * attribute(attribute_known))
    }
    function attribute_similarity() {
        expression { if(attribute_overlap() > 0,
            sum(join(query(attribute_values), attribute(attribute_values), f(x,y)(if(x == y, 1, 0))) * query(attribute_known) * attribute(attribute_known)) / attribute_overlap(), 0) }
    }
    function rated() {
        expression: sum(tensorFromLabels(attribute(business_id_num), business) * query(rated_businesses))
    }
    function total_weight() {
        expression: query(name_weight) * query(name_present) + query(category_weight) * category_available() + query(attribute_weight) * if(attribute_overlap() > 0, 1, 0)
    }
    function business_similarity() {
        expression { if(total_weight() > 0,
            (query(name_weight) * query(name_present) * name_similarity()
             + query(category_weight) * category_available() * hybrid_category()
             + query(attribute_weight) * if(attribute_overlap() > 0, attribute_similarity(), 0)) / total_weight(), 0) }
    }
    first-phase { expression: 0.9 * business_similarity() + 0.1 * rated() }
    match-features { name_similarity() category_similarity() hybrid_category() attribute_overlap() attribute_similarity() business_similarity() rated() }
}
