"""Shared JSONL input and rating evaluation."""

import json
import math


def read_rows(path):
    with path.open(encoding='utf-8') as source:
        return [json.loads(line) for line in source]


def evaluate(predictions, labels):
    ratings = {(row['user_id'], row['business_id']): row['stars'] for row in labels}
    pairs = [(row['user_id'], row['business_id']) for row in predictions]
    if len(ratings) != len(labels) or len(set(pairs)) != len(pairs) or set(pairs) != ratings.keys():
        raise ValueError('targets and labels must contain the same unique user–business pairs')
    errors = [(row['stars'] - ratings[pair]) ** 2 for row, pair in zip(predictions, pairs)]
    extreme_errors = [error for error, pair in zip(errors, pairs) if ratings[pair] in (1, 2, 5)]
    return {'count': len(errors), 'rmse': math.sqrt(math.fsum(errors) / len(errors)),
            'count_125': len(extreme_errors),
            'rmse_125': math.sqrt(math.fsum(extreme_errors) / len(extreme_errors)) if extreme_errors else None}
