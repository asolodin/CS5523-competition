#!/usr/bin/env python3
"""Evaluate EXP7's learned user and business vectors."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import torch

from experiments.exp7.model import RatingFactors
from src.evaluation import evaluate, read_rows

ROOT = Path(__file__).resolve().parents[2]


def predict(database, checkpoint, targets, batch_size, device):
    with database.open('rb') as stream:
        database_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if database_hash != checkpoint['database_sha256']:
        raise ValueError('Model and database do not match')
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
        businesses = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
    model = RatingFactors(checkpoint['users'], checkpoint['businesses'],
                          checkpoint['dimensions'], checkpoint['mean']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(targets), batch_size):
            batch = targets[start:start + batch_size]
            user_ids = torch.tensor([users.get(row['user_id'], -1) + 1 for row in batch], device=device)
            business_ids = torch.tensor([businesses.get(row['business_id'], -1) + 1 for row in batch], device=device)
            scores = model(user_ids, business_ids).cpu().tolist()
            predictions.extend({'user_id': row['user_id'], 'business_id': row['business_id'], 'stars': score}
                               for row, score in zip(batch, scores, strict=True))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp7')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if args.checkpoint is None:
        checkpoints = sorted((ROOT / 'tmp/artifacts/exp7').glob('run-*/model.pt'))
        if not checkpoints:
            parser.error('Train EXP7 first')
        args.checkpoint = checkpoints[-1]
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    targets = read_rows(args.targets)
    predictions = predict(args.database, checkpoint, targets, args.batch_size, device)
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('w') as stream:
        for row in predictions:
            stream.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp7', 'database': str(args.database), 'targets': str(args.targets),
               'checkpoint': str(args.checkpoint), 'device': str(device), 'output': str(output)}
    if args.labels:
        results['labels'] = str(args.labels)
        results['metrics'] = evaluate(predictions, read_rows(args.labels))
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
