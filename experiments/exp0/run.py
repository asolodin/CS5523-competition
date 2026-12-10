#!/usr/bin/env python3
"""Predict ratings from user mean ratings and business stars."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import tomllib
from uuid import uuid4

from src.evaluation import evaluate, read_rows
from src.baseline_predictor import predict, training_means

ROOT = Path(__file__).resolve().parents[2]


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


def parse_args(argv=None):
    config = tomllib.loads((ROOT / 'setup.toml').read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--database', type=Path, default=ROOT / config['stores']['database'])
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp0',
                        help='parent directory for run outputs')
    args = parser.parse_args(argv)
    allowed_roots = (ROOT / 'tmp/evaluation', ROOT / 'experiments/exp0/results')
    if not any(args.output.resolve().is_relative_to(root.resolve()) for root in allowed_roots):
        parser.error('output must be inside tmp/evaluation or experiments/exp0/results')
    return args


def main():
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    print(json.dumps(run(args.database, args.targets, args.labels, output), indent=2))


if __name__ == '__main__':
    main()
