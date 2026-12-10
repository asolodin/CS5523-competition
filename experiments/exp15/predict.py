"""Predict a rating from a deduplicated pool of review matches."""


def similarity_weight(path):
    first = max(0.0, min(1.0, path['first_score']))
    second = path['second_score']
    return first if second is None else first * max(0.0, min(1.0, second))


def predict_rating(pool, baseline, shrinkage):
    weights = {rating: 0.0 for rating in range(1, 6)}
    counts = {rating: 0 for rating in range(1, 6)}
    for review in pool:
        weight = max(similarity_weight(path) for path in review['paths'])
        weights[review['stars']] += weight
        counts[review['stars']] += 1
    total = sum(weights.values())
    if total == 0:
        return {'stars': baseline, 'baseline': baseline, 'pool_rating': None,
                'confidence': 0.0, 'rating_weights': weights, 'rating_counts': counts}
    pool_rating = sum(rating * weight for rating, weight in weights.items()) / total
    confidence = total / (len(pool) + shrinkage)
    return {'stars': confidence * pool_rating + (1 - confidence) * baseline,
            'baseline': baseline, 'pool_rating': pool_rating,
            'confidence': confidence, 'rating_weights': weights, 'rating_counts': counts}
