#!/usr/bin/env python3
"""Predict ratings from the most similar user–business review pairs."""

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import tomllib
from uuid import uuid4

import torch

from src.baseline_predictor import predict as baseline_predict, training_means
from src.evaluation import evaluate, read_rows


ROOT = Path(__file__).resolve().parents[2]


from src.review_pair_predictor import (batches, category_distances, load_categories, load_embeddings,
                                       load_histories, predict_batch, predict_matrix)


def run(args, output):
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else
                          'cpu' if args.device == 'auto' else args.device)
    targets = read_rows(args.targets)
    assignments, center_distances, missing_distance, has_categories = load_categories(
        args.database, args.clusters, args.distances)
    cases = load_histories(args.database, targets, assignments, has_categories)
    baseline = baseline_predict(targets, *training_means(args.database))
    for case, prediction in zip(cases, baseline, strict=True):
        case['baseline'] = prediction['stars']
        case.update(stars=prediction['stars'], pool_rating=None, pool_size=0, pair_count=0,
                    selected_pairs=0, confidence=0.0)
    vectors = load_embeddings(args.database, args.embeddings, device)
    output.mkdir(parents=True, exist_ok=False)
    matches_path = output / 'matches.jsonl'
    with torch.inference_mode(), (matches_path.open('w') if args.save_matches else nullcontext()) as match_file:
        for batch in batches(cases, args.batch_size, args.max_batch_comparisons):
            predict_batch(batch, vectors, device, args.top_fraction, args.shrinkage, assignments,
                          center_distances, missing_distance, args.distance_penalty, args.save_matches)
            if match_file is not None:
                for case in batch:
                    match_file.write(json.dumps({**case['target'], 'matches': case.pop('matches')}) + '\n')
    predictions = [{'user_id': case['target']['user_id'], 'business_id': case['target']['business_id'],
                    'stars': case['stars']} for case in cases]
    summary = {'experiment': 'exp16', 'targets': str(args.targets), 'device': str(device),
               'embedding_device': str(vectors.device), 'top_fraction': args.top_fraction,
               'shrinkage': args.shrinkage, 'distance_penalty': args.distance_penalty,
               'pairs_with_pool': sum(case['pool_size'] > 0 for case in cases),
               'target_clusters': dict(Counter(str(case['target_cluster']) for case in cases)),
               'output': str(output.resolve())}
    if args.labels is not None:
        labels = read_rows(args.labels)
        summary['metrics'] = evaluate(predictions, labels)
        summary['baseline_metrics'] = evaluate(baseline, labels)
    with (output / 'predictions.jsonl').open('w') as prediction_file, \
            (output / 'prediction_details.jsonl').open('w') as details_file:
        for case, prediction in zip(cases, predictions, strict=True):
            prediction_file.write(json.dumps(prediction) + '\n')
            details = {**prediction, **{key: case[key] for key in
                       ('baseline', 'pool_rating', 'pool_size', 'pair_count', 'selected_pairs', 'confidence',
                        'target_cluster')}}
            details_file.write(json.dumps(details) + '\n')
    (output / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def parse_args(argv=None):
    config = tomllib.loads((ROOT / 'setup.toml').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / config['stores']['database'])
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--embeddings', type=Path, default=ROOT / config['stores']['embeddings'])
    parser.add_argument('--clusters', type=Path, default=ROOT / config['selected']['exp16']['clusters'])
    parser.add_argument('--distances', type=Path, default=ROOT / config['selected']['exp16']['distances'])
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp16')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default=config['settings']['exp16']['device'])
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-batch-comparisons', type=int, default=4000000)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--save-matches', action='store_true', help='write selected review IDs and scores')
    parser.add_argument('--top-fraction', type=float, default=.025)
    parser.add_argument('--shrinkage', type=float, default=5)
    parser.add_argument('--distance-penalty', type=float, default=.4)
    args = parser.parse_args(argv)
    if (min(args.batch_size, args.max_batch_comparisons, args.threads) < 1 or
            not 0 < args.top_fraction <= 1 or min(args.shrinkage, args.distance_penalty) < 0):
        parser.error('batch limits must be positive, top fraction in (0, 1], and weights nonnegative')
    return args


def main():
    args = parse_args()
    name = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    print(json.dumps(run(args, args.output / name), indent=2), flush=True)


if __name__ == '__main__':
    main()
