#!/usr/bin/env python3
"""Predict ratings using Pearson neighbors in the same business cluster."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.business_similarity import fingerprint
from src.evaluation import evaluate, read_rows
from src.pearson_predictor import Exp1


ROOT = Path(__file__).resolve().parents[2]


def predict_one(model, clusters, user_id, business_id):
    user = model.users.get(user_id)
    business = model.businesses.get(business_id)
    history = model.cache.execute('SELECT business_id_num, rating FROM ratings WHERE user_id_num=?', (user,)).fetchall()
    neighbors = []
    if business is not None and clusters[business] >= 0:
        for other, rating in history:
            if other == business or clusters[other] != clusters[business]:
                continue
            b1, b2 = sorted((business, other))
            match = model.cache.execute('''SELECT correlation, co_rater_count FROM similarity
                WHERE b1=? AND b2=? AND co_rater_count>=? AND correlation>0''',
                (b1, b2, model.min_common)).fetchone()
            if match:
                correlation, count = match
                neighbors.append({'business_id_num': other, 'rating': rating,
                                  'similarity': float(f'{correlation:.3f}'), 'co_rater_count': count})
    neighbors.sort(key=lambda row: (-row['similarity'], row['business_id_num']))
    eligible = len(neighbors)
    neighbors = neighbors[:model.max_neighbors]
    weight = math.fsum(row['similarity'] for row in neighbors)
    if weight >= 0.0001:
        prediction = math.fsum(row['similarity'] * row['rating'] for row in neighbors) / weight
        method = 'pearson'
    elif history:
        prediction = math.fsum(rating for _, rating in history) / len(history)
        method = 'user_mean'
    else:
        prediction = model.cache.execute('SELECT AVG(rating) FROM ratings WHERE business_id_num=?', (business,)).fetchone()[0]
        method = 'business_mean' if prediction is not None else 'global_mean'
        if prediction is None:
            prediction = model.global_mean
    return {'user_id': user_id, 'business_id': business_id, 'stars': round(prediction, 1), 'method': method,
            'neighbor_count': len(neighbors), 'eligible_neighbors': eligible, 'neighbors': neighbors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--clusters', type=Path)
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp14')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--min-common', type=int, default=3)
    parser.add_argument('--max-neighbors', type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1 or args.min_common < 2 or args.max_neighbors < 1:
        parser.error('Workers and maximum neighbors must be positive, and minimum common must be at least 2')
    if args.clusters is None:
        available = sorted((ROOT / 'tmp/artifacts/exp14').glob('run-*/clusters.npz'))
        if not available:
            parser.error('Run EXP14 clustering first or provide --clusters')
        args.clusters = available[-1]
    cluster_metadata = json.loads((args.clusters.parent / 'results.json').read_text())
    if fingerprint(args.database) != cluster_metadata['database_sha256']:
        raise ValueError('Cluster assignments and database do not match')
    clusters = np.load(args.clusters)['assignments']
    targets = read_rows(args.targets)
    with Exp1(args.database, args.workers, args.min_common, args.max_neighbors) as model:
        if len(clusters) != len(model.businesses):
            raise ValueError('Cluster assignments and business counts do not match')
        predictions = [predict_one(model, clusters, row['user_id'], row['business_id']) for row in targets]
    output = args.output / f'run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    results = {'experiment': 'exp14', 'database': str(args.database), 'targets': str(args.targets),
               'clusters': str(args.clusters), 'min_common': args.min_common, 'max_neighbors': args.max_neighbors,
               'prediction_methods': dict(Counter(row['method'] for row in predictions)),
               'mean_neighbors': sum(row['neighbor_count'] for row in predictions) / len(predictions)}
    if args.labels is not None:
        results['labels'] = str(args.labels)
        results['metrics'] = evaluate(predictions, read_rows(args.labels))
    with (output / 'predictions.jsonl').open('w') as destination, (output / 'prediction_details.jsonl').open('w') as details:
        for row in predictions:
            destination.write(json.dumps({key: row[key] for key in ('user_id', 'business_id', 'stars')}) + '\n')
            details.write(json.dumps(row) + '\n')
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(f'Output: {output}')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
