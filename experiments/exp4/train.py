#!/usr/bin/env python3
"""Fit EXP4's neighbor-group weights on the training holdout."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.optimize import minimize

from experiments.exp4.predictors import base_predictions, latest_mlp_checkpoint, latest_pair_checkpoint
from src.evaluation import read_rows
from src.pair_prediction import predict_pair_ratings


ROOT = Path(__file__).resolve().parents[2]


def fit_weights(pearson, mlp, ratings):
    difference = pearson - mlp
    denominator = difference @ difference
    if denominator == 0:
        return 0.0
    return float(np.clip((difference @ (ratings - mlp)) / denominator, 0, 1))


def fit_blend(predictions, ratings):
    def loss(weights):
        return float(np.mean((predictions @ weights - ratings) ** 2))

    def gradient(weights):
        return 2 * predictions.T @ (predictions @ weights - ratings) / len(ratings)

    count = predictions.shape[1]
    result = minimize(loss, np.full(count, 1 / count), jac=gradient, method='SLSQP',
                      bounds=[(0, 1)] * count,
                      constraints={'type': 'eq', 'fun': lambda weights: weights.sum() - 1,
                                   'jac': lambda weights: np.ones(count)},
                      options={'ftol': 1e-12, 'maxiter': 1000})
    if not result.success:
        raise ValueError(result.message)
    return result.x.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/review_features')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--pair-checkpoint', type=Path)
    parser.add_argument('--targets', type=Path, default=ROOT / 'tmp/data/train_split/holdout_targets.jsonl')
    parser.add_argument('--labels', type=Path, default=ROOT / 'tmp/data/train_split/holdout_ratings.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp4')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    checkpoint = args.checkpoint or latest_mlp_checkpoint(ROOT)
    pair_checkpoint = args.pair_checkpoint or latest_pair_checkpoint(ROOT)
    targets = read_rows(args.targets)
    labels = {(row['user_id'], row['business_id']): row['stars'] for row in read_rows(args.labels)}
    pairs = [(row['user_id'], row['business_id']) for row in targets]
    if len(set(pairs)) != len(pairs) or set(pairs) != labels.keys():
        raise ValueError('training targets and labels must contain the same unique pairs')
    print(f'Generating base predictions for {len(pairs):,} training-holdout pairs', flush=True)
    pearson, mlp = base_predictions(args.database, args.data, checkpoint, targets, args.workers)
    pair_ratings = predict_pair_ratings(args.database, args.data, pair_checkpoint, targets)
    groups = np.digitize([row['neighbor_count'] for row in pearson], [4, 10])
    predictions = np.column_stack(([row['stars'] for row in pearson], mlp, pair_ratings))
    y = np.array([labels[pair] for pair in pairs])
    weights = [fit_blend(predictions[groups == group], y[groups == group]) for group in range(3)]
    with checkpoint.open('rb') as source:
        checkpoint_sha = hashlib.file_digest(source, 'sha256').hexdigest()
    with args.database.open('rb') as source:
        database_sha = hashlib.file_digest(source, 'sha256').hexdigest()
    with pair_checkpoint.open('rb') as source:
        pair_sha = hashlib.file_digest(source, 'sha256').hexdigest()
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    selector = {'models': ['exp1', 'exp3', 'exp10'], 'group_weights': weights, 'training_pairs': len(pairs),
                'group_counts': [int((groups == group).sum()) for group in range(3)],
                'mlp_checkpoint': str(checkpoint.resolve()), 'mlp_sha256': checkpoint_sha,
                'pair_checkpoint': str(pair_checkpoint.resolve()), 'pair_sha256': pair_sha,
                'database_sha256': database_sha}
    (output / 'selector.json').write_text(json.dumps(selector, indent=2) + '\n')
    print(f'Saved selector to {output / "selector.json"}')
    print(json.dumps(selector, indent=2))


if __name__ == '__main__':
    main()
