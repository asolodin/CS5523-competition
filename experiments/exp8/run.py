#!/usr/bin/env python3
"""Predict ratings from user and business cluster averages."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np

from src.evaluation import evaluate, read_rows

ROOT = Path(__file__).resolve().parents[2]


def sums(indices, ratings, size):
    return np.bincount(indices, weights=ratings, minlength=size), np.bincount(indices, minlength=size)


class ClusterRatings:
    def __init__(self, database, clusters):
        with np.load(clusters, allow_pickle=False) as saved:
            with database.open('rb') as source:
                database_hash = hashlib.file_digest(source, 'sha256').hexdigest()
            if str(saved['database_sha256']) != database_hash:
                raise ValueError('Cluster assignments and database do not match')
            self.user_groups = saved['user_clusters']
            self.business_groups = saved['business_clusters']
            user_group_count = len(saved['user_centers'])
            self.business_group_count = len(saved['business_centers'])
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            self.users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
            self.businesses = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
            self.ratings = {(user, business): stars for user, business, stars in db.execute(
                'SELECT user_id_num, business_id_num, stars FROM train_review ORDER BY review_id_num')}
        triples = np.asarray([(user, business, stars) for (user, business), stars in self.ratings.items()], dtype=np.int64)
        user, business, rating = triples.T
        user_group = self.user_groups[user]
        business_group = self.business_groups[business]
        specific = user_group * len(self.business_groups) + business
        cluster_pair = user_group * self.business_group_count + business_group
        self.specific_sum, self.specific_count = sums(specific, rating, user_group_count * len(self.business_groups))
        self.cluster_sum, self.cluster_count = sums(cluster_pair, rating, user_group_count * self.business_group_count)
        self.user_sum, self.user_count = sums(user, rating, len(self.user_groups))
        self.business_sum, self.business_count = sums(business, rating, len(self.business_groups))
        self.global_sum, self.global_count = int(rating.sum()), len(rating)

    def predict(self, user_id, business_id, blend_count=10, exclude_pair=False):
        user = self.users.get(user_id, -1)
        business = self.businesses.get(business_id, -1)
        user_group = int(self.user_groups[user]) if user >= 0 else -1
        business_group = int(self.business_groups[business]) if business >= 0 else -1
        removed = self.ratings.get((user, business)) if exclude_pair else None
        removed_count = int(removed is not None)
        removed_sum = removed or 0
        specific_sum = specific_count = cluster_sum = cluster_count = 0
        if user_group >= 0 and business >= 0:
            index = user_group * len(self.business_groups) + business
            specific_sum = self.specific_sum[index] - removed_sum
            specific_count = int(self.specific_count[index]) - removed_count
        if user_group >= 0 and business_group >= 0:
            index = user_group * self.business_group_count + business_group
            cluster_sum = self.cluster_sum[index] - removed_sum
            cluster_count = int(self.cluster_count[index]) - removed_count
        specific = float(specific_sum / specific_count) if specific_count else None
        broad = float(cluster_sum / cluster_count) if cluster_count else None
        weight = specific_count / (specific_count + blend_count) if specific_count else 0.0
        if specific is not None and broad is not None:
            stars, method = weight * specific + (1 - weight) * broad, 'cluster_blend'
        elif specific is not None:
            stars, method = specific, 'cluster_business'
        elif broad is not None:
            stars, method = broad, 'cluster_pair'
        else:
            user_count = int(self.user_count[user]) - removed_count if user >= 0 else 0
            business_count = int(self.business_count[business]) - removed_count if business >= 0 else 0
            if user_count:
                stars, method = (self.user_sum[user] - removed_sum) / user_count, 'user_mean'
            elif business_count:
                stars, method = (self.business_sum[business] - removed_sum) / business_count, 'business_mean'
            elif self.global_count > removed_count:
                stars, method = (self.global_sum - removed_sum) / (self.global_count - removed_count), 'global_mean'
            else:
                stars, method = None, 'no_ratings'
        return {'user_id': user_id, 'business_id': business_id, 'stars': float(stars) if stars is not None else None, 'method': method,
                'user_cluster': user_group if user_group >= 0 else None,
                'business_cluster': business_group if business_group >= 0 else None,
                'specific_average': specific, 'specific_count': specific_count,
                'cluster_average': broad, 'cluster_count': cluster_count, 'specific_weight': weight}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--clusters', type=Path)
    parser.add_argument('--blend-count', type=float, default=10)
    parser.add_argument('--exclude-target-pair', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp8')
    args = parser.parse_args()
    if args.blend_count <= 0:
        parser.error('blend count must be positive')
    if args.clusters is None:
        clusters = sorted((ROOT / 'tmp/artifacts/exp8').glob('run-*/clusters.npz'))
        if not clusters:
            parser.error('Train EXP8 first')
        args.clusters = clusters[-1]
    targets = read_rows(args.targets)
    model = ClusterRatings(args.database, args.clusters)
    predictions = [model.predict(row['user_id'], row['business_id'], args.blend_count, args.exclude_target_pair)
                   for row in targets]
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('w') as scores, (output / 'prediction_details.jsonl').open('w') as details:
        for row in predictions:
            scores.write(json.dumps({key: row[key] for key in ('user_id', 'business_id', 'stars')}) + '\n')
            details.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp8', 'database': str(args.database), 'targets': str(args.targets),
               'clusters': str(args.clusters), 'blend_count': args.blend_count,
               'exclude_target_pair': args.exclude_target_pair, 'output': str(output.resolve()),
               'prediction_methods': dict(Counter(row['method'] for row in predictions)),
               'specific_business_available': sum(row['specific_count'] > 0 for row in predictions),
               'cluster_pair_available': sum(row['cluster_count'] > 0 for row in predictions)}
    if args.labels:
        results['labels'] = str(args.labels)
        labels = read_rows(args.labels)
        pairs = {(row['user_id'], row['business_id']) for row in predictions}
        if len(pairs) != len(predictions) or pairs != {(row['user_id'], row['business_id']) for row in labels} or len(labels) != len(pairs):
            raise ValueError('Targets and labels must contain the same unique user–business pairs')
        available = [row for row in predictions if row['stars'] is not None]
        available_pairs = {(row['user_id'], row['business_id']) for row in available}
        results['missing'] = len(predictions) - len(available)
        results['metrics'] = evaluate(available, [row for row in labels if (row['user_id'], row['business_id']) in available_pairs]) if available else None
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
