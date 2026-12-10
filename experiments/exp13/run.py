"""Predict target ratings with a trained EXP13 head and cached entity summaries."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import torch

from experiments.exp13 import predictor
from src.evaluation import evaluate, read_rows

ROOT = predictor.ROOT


def run(args):
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    targets = read_rows(args.targets)
    profiles = predictor.read_profiles(args.profiles)
    for kind, field in (('users', 'user_id'), ('businesses', 'business_id')):
        needed = {r[field] for r in targets}
        missing = needed - profiles[kind].keys()
        if missing:
            raise ValueError(f'{len(missing)} {kind} profiles are missing for these targets')
        profiles[kind] = {key: profiles[kind][key] for key in needed}
    embeddings = predictor.encode_profiles(profiles, args.embedding_cache)
    inputs, _ = predictor.pair_inputs(args.database, args.data, targets, profiles, embeddings, checkpoint['scaling'])
    ratings = predictor.predict_head(inputs, args.checkpoint)
    rows = [{'user_id': t['user_id'], 'business_id': t['business_id'], 'stars': rating}
            for t, rating in zip(targets, ratings, strict=True)]
    result = {'experiment': 'exp13', 'mode': checkpoint['mode'], 'checkpoint': str(args.checkpoint),
              'targets': str(args.targets), 'profiles': [str(p) for p in args.profiles], 'count': len(rows)}
    if args.labels is not None:
        result['metrics'] = evaluate(rows, read_rows(args.labels))
    output = args.output / f'run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'{output}\n{json.dumps(result, indent=2)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/exp3/full')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--profiles', type=Path, nargs='+', help='directories with users.jsonl and businesses.jsonl')
    parser.add_argument('--embedding-cache', type=Path)
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp13')
    args = parser.parse_args()
    if args.checkpoint is None:
        options = sorted((ROOT / 'tmp/artifacts/exp13').glob('*/heads/combined.pt'))
        if not options:
            parser.error('supply a trained --checkpoint')
        args.checkpoint = options[-1]
    if args.profiles is None:
        options = sorted((ROOT / 'tmp/artifacts/exp13/validation').glob('run-*/complete.json'))
        if not options:
            parser.error('supply completed --profiles')
        args.profiles = [options[-1].parent]
    if args.embedding_cache is None:
        args.embedding_cache = args.checkpoint.parent.parent / 'embeddings'
    run(args)


if __name__ == '__main__':
    main()
