#!/usr/bin/env python3
"""Predict ratings using the Vespa review ranking model."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from src.evaluation import evaluate, read_rows
from src.review_ranker import ReviewRanker, predict_one


ROOT = Path(__file__).resolve().parents[2]


def run(args, output):
    targets = read_rows(args.targets)
    model = ReviewRanker(args.database, args.embeddings, args.index_dir, args.name)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            predictions = []
            for prediction in pool.map(lambda row: predict_one(model, row['user_id'], row['business_id']), targets):
                predictions.append(prediction)
                if len(predictions) % 1000 == 0 or len(predictions) == len(targets):
                    print(f'Predicted {len(predictions):,}/{len(targets):,} pairs', flush=True)
        results = {'experiment': 'exp6', 'database': str(args.database), 'targets': str(args.targets),
                   'model_sha256': model.model_sha256, 'prediction_methods': dict(Counter(row['method'] for row in predictions)),
                   'output': str(output.resolve())}
        if args.labels:
            results['labels'] = str(args.labels)
            results['metrics'] = evaluate(predictions, read_rows(args.labels))
        output.mkdir(parents=True, exist_ok=False)
        with (output / 'predictions.jsonl').open('w') as destination, (output / 'prediction_details.jsonl').open('w') as details:
            for row in predictions:
                destination.write(json.dumps({key: row[key] for key in ('user_id', 'business_id', 'stars')}) + '\n')
                details.write(json.dumps(row) + '\n')
        (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
        return results
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp6')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    allowed = (ROOT / 'tmp/scratch', ROOT / 'tmp/evaluation', ROOT / 'experiments/exp6/results')
    if not any(args.output.resolve().is_relative_to(path.resolve()) for path in allowed):
        parser.error('output must be inside tmp/scratch, tmp/evaluation, or experiments/exp6/results')
    if args.workers < 1:
        parser.error('workers must be positive')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    print(json.dumps(run(args, output), indent=2))


if __name__ == '__main__':
    main()
