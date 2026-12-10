"""Evaluate EXP3 using its selected training split and checkpoint."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tomllib
from uuid import uuid4

import torch

from src.evaluation import evaluate, read_rows
from src.mlp_prediction import ROOT, features, predict, target_features
from src.rating_mlp import RatingMLP


def parse_args(argv=None):
    config = tomllib.loads((ROOT / 'setup.toml').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / config['stores']['database'])
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--data', type=Path, default=ROOT / config['stores']['full_history'])
    parser.add_argument('--checkpoint', type=Path, default=ROOT / config['selected']['exp3']['checkpoint'])
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp3')
    return parser.parse_args(argv)


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    metadata = json.loads((args.data / 'metadata.json').read_text())
    if metadata != checkpoint['metadata']:
        raise ValueError('checkpoint and feature cache do not match')
    with args.database.open('rb') as source:
        database_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    if database_hash != metadata['database_sha256']:
        raise ValueError('database differs from the training data')
    targets = read_rows(args.targets)
    examples = target_features(args.database, targets)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RatingMLP(checkpoint['input_width']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    ratings = predict(model, features(args.data, examples, checkpoint), device, args.batch_size)
    predictions = [dict(target, stars=rating) for target, rating in zip(targets, ratings, strict=True)]
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('x') as stream:
        for row in predictions:
            stream.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp3', 'device': str(device), 'checkpoint': str(args.checkpoint),
               'cache': str(args.data), 'output': str(output.resolve())}
    if args.labels is not None:
        results['metrics'] = evaluate(predictions, read_rows(args.labels))
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
