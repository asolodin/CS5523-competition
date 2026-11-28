#!/usr/bin/env python3
"""Predict ratings using the EXP4 blend."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from experiments.exp4.predictors import base_predictions
from src.evaluation import evaluate, read_rows
from src.pair_prediction import predict_pair_ratings


ROOT = Path(__file__).resolve().parents[2]


def last_reviews(database, targets):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
        businesses = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
        wanted = {(users[u], businesses[b]): (u, b) for u, b in targets if u in users and b in businesses}
        found = {}
        for user, business, stars in db.execute('SELECT user_id_num, business_id_num, stars FROM train_review ORDER BY review_id_num DESC'):
            pair = wanted.pop((user, business), None)
            if pair is not None:
                found[pair] = stars
        return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/review_features')
    parser.add_argument('--selector', type=Path)
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--no-shortcut', dest='shortcut', action='store_false', default=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp4')
    args = parser.parse_args()
    allowed = (ROOT / 'tmp/scratch', ROOT / 'tmp/evaluation', ROOT / 'experiments/exp4/results')
    if not any(args.output.resolve().is_relative_to(path.resolve()) for path in allowed):
        parser.error('output must be inside tmp/scratch, tmp/evaluation, or experiments/exp4/results')
    selectors = sorted((ROOT / 'tmp/artifacts/exp4').glob('run-*/selector.json'))
    selector_path = args.selector or (selectors[-1] if selectors else None)
    if selector_path is None:
        parser.error('no selector found; train EXP4 first')
    selector = json.loads(selector_path.read_text())
    checkpoint = Path(selector['mlp_checkpoint'])
    inputs = [(checkpoint, selector['mlp_sha256']), (args.database, selector['database_sha256'])]
    pair_checkpoint = Path(selector['pair_checkpoint']) if 'pair_checkpoint' in selector else None
    if pair_checkpoint:
        inputs.append((pair_checkpoint, selector['pair_sha256']))
    for path, expected in inputs:
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f'{path} differs from the selector training input')
    targets = read_rows(args.targets)
    pairs = [(row['user_id'], row['business_id']) for row in targets]
    known = last_reviews(args.database, pairs) if args.shortcut else {}
    selected = [row for row in targets if (row['user_id'], row['business_id']) not in known]
    pearson, mlp = base_predictions(args.database, args.data, checkpoint, selected, args.workers) if selected else ([], [])
    pair_ratings = predict_pair_ratings(args.database, args.data, pair_checkpoint, selected) if selected and pair_checkpoint else [None] * len(selected)
    blended = {}
    for target, prediction, mlp_rating, pair_rating in zip(selected, pearson, mlp, pair_ratings, strict=True):
        count = prediction['neighbor_count']
        group = 0 if count < 4 else 1 if count < 10 else 2
        if pair_checkpoint:
            weights = selector['group_weights'][group]
            stars = weights[0] * prediction['stars'] + weights[1] * mlp_rating + weights[2] * pair_rating
        else:
            weight = selector['pearson_weights'][group]
            stars = weight * prediction['stars'] + (1 - weight) * mlp_rating
        result = {'stars': stars, 'method': 'blend', 'neighbor_count': count,
                  'pearson': prediction['stars'], 'mlp': mlp_rating}
        if pair_checkpoint:
            result['exp10'] = pair_rating
        blended[(target['user_id'], target['business_id'])] = result
    predictions = []
    for user, business in pairs:
        pair = (user, business)
        result = {'stars': known[pair], 'method': 'training_review'} if pair in known else blended[pair]
        predictions.append({'user_id': user, 'business_id': business, **result})
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('x') as destination, (output / 'prediction_details.jsonl').open('x') as details:
        for row in predictions:
            destination.write(json.dumps({key: row[key] for key in ('user_id', 'business_id', 'stars')}) + '\n')
            details.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp4', 'selector': str(selector_path), 'targets': str(args.targets),
               'shortcut': args.shortcut, 'shortcut_pairs': len(known), 'output': str(output.resolve())}
    if args.labels:
        results['metrics'] = evaluate(predictions, read_rows(args.labels))
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
