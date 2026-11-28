#!/usr/bin/env python3
"""Predict ratings from user mean ratings and business stars."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.evaluation import evaluate, read_rows

ROOT = Path(__file__).resolve().parents[2]


def training_means(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = dict(db.execute('''SELECT u.user_id, AVG(r.stars)
            FROM train_review r JOIN users u ON r.user_id_num=u.user_id_num GROUP BY u.user_id'''))
        businesses = dict(db.execute('''SELECT b.business_id, AVG(r.stars)
            FROM train_review r JOIN businesses b ON r.business_id_num=b.business_id_num GROUP BY b.business_id'''))
        business_stars = dict(db.execute('SELECT business_id, stars FROM businesses WHERE stars IS NOT NULL'))
        global_mean = db.execute('SELECT AVG(stars) FROM train_review').fetchone()[0]
    if global_mean is None:
        raise ValueError('training reviews are empty')
    return users, businesses, business_stars, global_mean


def predict(targets, users, businesses, business_stars, global_mean):
    predictions = []
    for row in targets:
        user, business = row['user_id'], row['business_id']
        if user in users and business in business_stars:
            rating, method = 0.75 * users[user] + 0.25 * business_stars[business], 'blend'
        elif user in users:
            rating, method = users[user], 'user_mean'
        elif business in business_stars:
            rating, method = business_stars[business], 'business_stars'
        elif business in businesses:
            rating, method = businesses[business], 'business_mean'
        else:
            rating, method = global_mean, 'global_mean'
        predictions.append({'user_id': user, 'business_id': business, 'stars': rating, 'method': method})
    return predictions


def run(database, targets_path, labels_path, output):
    users, businesses, business_stars, global_mean = training_means(database)
    targets = read_rows(targets_path)
    predictions = predict(targets, users, businesses, business_stars, global_mean)
    results = {'experiment': 'exp0', 'database': str(database), 'targets': str(targets_path),
               'output': str(output.resolve()),
               'prediction_methods': dict(Counter(row['method'] for row in predictions))}
    if labels_path is not None:
        results['labels'] = str(labels_path)
        results['metrics'] = evaluate(predictions, read_rows(labels_path))

    output.mkdir(parents=True, exist_ok=False)
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as destination, \
         (output / 'prediction_details.jsonl').open('w', encoding='utf-8') as details:
        for row in predictions:
            destination.write(json.dumps({key: row[key] for key in ('user_id', 'business_id', 'stars')}) + '\n')
            details.write(json.dumps(row) + '\n')
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp0',
                        help='parent directory for run outputs')
    args = parser.parse_args()
    allowed_roots = (ROOT / 'tmp/scratch', ROOT / 'tmp/evaluation', ROOT / 'experiments/exp0/results')
    if not any(args.output.resolve().is_relative_to(root.resolve()) for root in allowed_roots):
        parser.error('output must be inside tmp/scratch, tmp/evaluation, or experiments/exp0/results')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    print(json.dumps(run(args.database, args.targets, args.labels, output), indent=2))


if __name__ == '__main__':
    main()
