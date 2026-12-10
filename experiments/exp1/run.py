#!/usr/bin/env python3
"""Predict ratings using Pearson similarity between businesses."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import tomllib
from uuid import uuid4

from src.pearson_predictor import Exp1, predict_one
from src.evaluation import evaluate, read_rows


ROOT = Path(__file__).resolve().parents[2]



def run(database, targets_path, labels_path, output, workers=12, min_common=3, max_neighbors=10):
    targets = read_rows(targets_path)
    with Exp1(database, workers, min_common, max_neighbors) as model:
        predictions = [predict_one(model, row['user_id'], row['business_id']) for row in targets]
    results = {'experiment': 'exp1', 'database': str(database), 'targets': str(targets_path),
               'output': str(output.resolve()), 'min_common': min_common, 'max_neighbors': max_neighbors,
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
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp1', help='parent directory for run outputs')
    parser.add_argument('--workers', type=int, default=config['settings']['exp1']['workers'], help='workers used to build similarities')
    parser.add_argument('--min-common', type=int, default=3)
    parser.add_argument('--max-neighbors', type=int, default=10)
    args = parser.parse_args(argv)
    allowed = (ROOT / 'tmp/evaluation', ROOT / 'experiments/exp1/results')
    if not any(args.output.resolve().is_relative_to(root.resolve()) for root in allowed):
        parser.error('output must be inside tmp/evaluation or experiments/exp1/results')
    if args.workers < 1 or args.min_common < 2 or args.max_neighbors < 1:
        parser.error('workers and max-neighbors must be positive; min-common must be at least 2')
    return args


def main():
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    print(json.dumps(run(args.database, args.targets, args.labels, output, args.workers,
                         args.min_common, args.max_neighbors), indent=2))


if __name__ == '__main__':
    main()
