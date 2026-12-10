#!/usr/bin/env python3
"""Evaluate EXP10's rating head or rating-specific pair clusters."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tomllib
from uuid import uuid4

import numpy as np
import torch
from experiments.exp10.predictor import Predictor, cluster_prediction
from src.evaluation import evaluate, read_rows


ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv=None):
    config = tomllib.loads((ROOT / 'setup.toml').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / config['stores']['database'])
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--data', type=Path, default=ROOT / config['stores']['review_features'])
    parser.add_argument('--checkpoint', type=Path, default=ROOT / config['selected']['exp10']['checkpoint'])
    parser.add_argument('--method', choices=('rating', 'cluster'), default='rating')
    parser.add_argument('--centers', type=Path)
    parser.add_argument('--cluster-neighbors', choices=(1, 2), type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp10')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    return args


def main():
    args = parse_args()
    model = Predictor(args.database, args.data, args.checkpoint)
    device = model.device
    centers = ratings = None
    if args.method == 'cluster':
        if args.centers is None:
            choices = sorted((ROOT / 'tmp/artifacts/exp10/clusters').glob('run-*/centers.npz'))
            if not choices:
                raise ValueError('Fit EXP10 clusters first')
            args.centers = choices[-1]
        with args.checkpoint.open('rb') as stream:
            model_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        with np.load(args.centers) as saved:
            if str(saved['model_sha256']) != model_hash:
                raise ValueError('Cluster centers and model do not match')
            centers = torch.as_tensor(saved['centers'], dtype=torch.float32, device=device)
            ratings = torch.as_tensor(saved['ratings'], dtype=torch.long, device=device)
    targets = read_rows(args.targets)
    scores = model.predict(targets, args.batch_size, centers, ratings, args.cluster_neighbors)
    predictions = [{'user_id': row['user_id'], 'business_id': row['business_id'], 'stars': score}
                   for row, score in zip(targets, scores, strict=True)]
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('w') as stream:
        for row in predictions:
            stream.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp10', 'method': args.method, 'device': str(device),
               'checkpoint': str(args.checkpoint), 'centers': str(args.centers) if args.centers else None,
               'cluster_neighbors': args.cluster_neighbors if args.method == 'cluster' else None,
               'targets': str(args.targets), 'output': str(output)}
    if args.labels:
        results['metrics'] = evaluate(predictions, read_rows(args.labels))
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
