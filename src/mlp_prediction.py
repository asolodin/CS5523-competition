#!/usr/bin/env python3
"""Evaluate EXP3 on a target dataset."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
import torch

from src.review_features import History
from src.rating_mlp import ROOT, RatingMLP, input_vectors, load_cache
from src.evaluation import evaluate, read_rows


def predict(model, vectors, device, batch_size):
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(vectors), batch_size):
            batch = torch.from_numpy(vectors[start:start + batch_size]).to(device)
            output.extend(model(batch).cpu().tolist())
    return output


def features(cache, examples, checkpoint):
    _, arrays = load_cache(cache)
    user_ids = np.array([row['user'] for row in examples])
    business_ids = np.array([row['business'] for row in examples])
    mean = np.array(checkpoint['numeric_mean'], dtype=np.float32)
    scale = np.array(checkpoint['numeric_scale'], dtype=np.float32)
    stars = arrays['business_stars'][business_ids] if checkpoint.get('uses_business_stars') else None
    return input_vectors(arrays['user_vectors'][user_ids], arrays['business_vectors'][business_ids],
                         np.array([row['user_history'] for row in examples], dtype=np.float32),
                         np.array([row['business_history'] for row in examples], dtype=np.float32), mean, scale, stars)


def target_features(database, rows):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        user_ids = dict(db.execute('SELECT user_id, user_id_num FROM users'))
        business_ids = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
        pairs = [(user_ids[row['user_id']], business_ids[row['business_id']]) for row in rows]
        needed_users = {user for user, _ in pairs}
        needed_businesses = {business for _, business in pairs}
        users, businesses = {}, {}
        for user, business, rating in db.execute('SELECT user_id_num, business_id_num, stars FROM train_review ORDER BY julianday(date), review_id_num'):
            if user in needed_users:
                users.setdefault(user, History()).update(business, rating)
            if business in needed_businesses:
                businesses.setdefault(business, History()).update(user, rating)
        empty = History()
        return [{'user': user, 'business': business,
                 'user_history': users.get(user, empty).features(business),
                 'business_history': businesses.get(business, empty).features(user)}
                for user, business in pairs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp3')
    args = parser.parse_args()
    if args.checkpoint is None:
        checkpoints = sorted((ROOT / 'tmp/artifacts/exp3_full_history/full').glob('run-*/model.pt'))
        if not checkpoints:
            parser.error('no checkpoint found; train EXP3 first')
        args.checkpoint = checkpoints[-1]
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if args.data is None:
        scope = checkpoint['metadata'].get('history_scope')
        args.data = ROOT / ('tmp/data/exp3/full_history' if scope == 'full_training_excluding_target_pair' else 'tmp/data/exp3/full')
    metadata = json.loads((args.data / 'metadata.json').read_text())
    if metadata != checkpoint['metadata']:
        raise ValueError('checkpoint and feature cache do not match')
    with args.database.open('rb') as source:
        database_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    if database_hash != metadata['database_sha256']:
        raise ValueError('database differs from the training data')
    targets = read_rows(args.targets)
    labels = read_rows(args.labels) if args.labels else None
    examples = target_features(args.database, targets)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RatingMLP(checkpoint['input_width']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    ratings = predict(model, features(args.data, examples, checkpoint), device, args.batch_size)
    predictions = [dict(target, stars=rating) for target, rating in zip(targets, ratings)]
    output = args.output / f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('w') as stream:
        for row in predictions:
            stream.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp3', 'device': str(device), 'checkpoint': str(args.checkpoint),
               'cache': str(args.data), 'output': str(output.resolve())}
    if labels is not None:
        results['metrics'] = evaluate(predictions, labels)
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
