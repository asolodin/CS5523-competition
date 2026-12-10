"""Training and inference features for EXP15's rating correction model."""

from experiments.exp15.predict import similarity_weight


FEATURE_NAMES = (
    'baseline', 'heuristic_prediction', 'pool_rating', 'pool_confidence', 'pool_size',
    'source_count', 'supporting_sources', 'target_cluster_history', 'cluster_rank', 'all_history',
    *(f'{name}_{rating}' for rating in range(1, 6)
      for name in ('count', 'weight_sum', 'weight_mean', 'weight_max', 'source_count')),
)


def pool_features(case):
    pool = case['pool']
    source_ids = {path['source_review_id'] for review in pool for path in review['paths']}
    selected = next((attempt for attempt in case['attempts']
                     if attempt['cluster'] == case['selected_cluster']), None)
    sources = selected['sources'] if selected else []
    rank = selected['rank'] if selected and selected['rank'] is not None else -1
    values = [case['baseline'], case.get('heuristic_stars', case['stars']),
              case['pool_rating'] if case['pool_rating'] is not None else case['baseline'],
              case['confidence'], len(pool), len(sources), len(source_ids), case['history_count'],
              rank, int(case['selected_cluster'] == 'all')]
    for rating in range(1, 6):
        weights = [max(similarity_weight(path) for path in review['paths'])
                   for review in pool if review['stars'] == rating]
        values.extend((len(weights), sum(weights), sum(weights) / len(weights) if weights else 0.0,
                       max(weights, default=0.0), sum(source['stars'] == rating for source in sources)))
    return values
