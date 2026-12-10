#!/usr/bin/env python3
"""Evaluate EXP10's rating head or rating-specific pair clusters."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from experiments.exp10.cluster import load_model
from src.evaluation import evaluate, read_rows
from src.mlp_prediction import features, target_features


ROOT = Path(__file__).resolve().parents[2]


def cluster_prediction(vectors, centers, ratings, neighbors):
    distances = torch.cdist(F.normalize(vectors, dim=1).double(), centers.double())
    nearest, indices = distances.topk(neighbors, dim=1, largest=False)
    values = ratings[indices].to(distances.dtype)
    if neighbors == 1:
        return values[:, 0]
    total = nearest.sum(dim=1)
    weight = torch.where(total == 0, 0.5, nearest[:, 0] / total.clamp_min(torch.finfo(total.dtype).tiny))
    return values[:, 0] + weight * (values[:, 1] - values[:, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/review_features')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--method', choices=('rating', 'cluster'), default='rating')
    parser.add_argument('--centers', type=Path)
    parser.add_argument('--cluster-neighbors', choices=(1, 2), type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp10')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if args.checkpoint is None:
        checkpoints = sorted((ROOT / 'tmp/artifacts/exp10').glob('run-*/model.pt'))
        if not checkpoints:
            parser.error('Train EXP10 first')
        args.checkpoint = checkpoints[-1]
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    metadata = json.loads((args.data / 'metadata.json').read_text())
    with args.database.open('rb') as stream:
        database_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if checkpoint['metadata'] != metadata or checkpoint['database_sha256'] != database_hash:
        raise ValueError('Model, feature cache, and database do not match')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    centers = ratings = None
    if args.method == 'cluster':
        if args.centers is None:
            choices = sorted((ROOT / 'tmp/artifacts/exp10/clusters').glob('run-*/centers.npz'))
            if not choices:
                parser.error('Fit EXP10 clusters first')
            args.centers = choices[-1]
        with args.checkpoint.open('rb') as stream:
            model_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        with np.load(args.centers) as saved:
            if str(saved['model_sha256']) != model_hash:
                raise ValueError('Cluster centers and model do not match')
            centers = torch.as_tensor(saved['centers'], dtype=torch.float32, device=device)
            ratings = torch.as_tensor(saved['ratings'], dtype=torch.long, device=device)
    targets = read_rows(args.targets)
    examples = target_features(args.database, targets)
    vectors = features(args.data, examples, checkpoint)
    model = load_model(checkpoint, device)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(targets), args.batch_size):
            end = min(start + args.batch_size, len(targets))
            inputs = torch.from_numpy(vectors[start:end]).to(device)
            users = torch.tensor([row['user'] for row in examples[start:end]], dtype=torch.long, device=device)
            businesses = torch.tensor([row['business'] for row in examples[start:end]], dtype=torch.long, device=device)
            pair_vectors, scores = model(inputs, users, businesses)
            if args.method == 'cluster':
                scores = cluster_prediction(pair_vectors, centers, ratings, args.cluster_neighbors)
            predictions.extend({'user_id': row['user_id'], 'business_id': row['business_id'], 'stars': score}
                               for row, score in zip(targets[start:end], scores.cpu().tolist(), strict=True))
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
