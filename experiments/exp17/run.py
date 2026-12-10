"""Predict ratings using the neighbor-aware linear selector."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from experiments.exp17.common import ROOT, config, load_selector
from experiments.exp17.model import neighborhood_features, predict
from src.ensemble_inputs import predict_bases
from src.evaluation import evaluate, read_rows
from src.review_shortcut import LATEST_REVIEW_WEIGHT, shortcut_ratings


def main():
    settings = config()
    options = settings['settings']['exp17']
    selected = settings['selected'].get('exp17', {}).get('checkpoint')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selector', type=Path, default=ROOT / selected if selected else None)
    parser.add_argument('--database', type=Path)
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--no-shortcut', dest='shortcut', action='store_false', default=True)
    parser.add_argument('--workers', type=int, default=options['workers'])
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default=options['device'])
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp17')
    args = parser.parse_args()
    if args.selector is None:
        parser.error('select a trained checkpoint in setup.toml or pass --selector')
    selector, paths = load_selector(args.selector, args.database, args.workers)
    targets = read_rows(args.targets)
    pairs = [(row['user_id'], row['business_id']) for row in targets]
    known = shortcut_ratings(paths['database'], pairs) if args.shortcut else {}
    selected_targets = [row for row in targets if (row['user_id'], row['business_id']) not in known]
    blended = {}
    if selected_targets:
        print(f"Computing {', '.join(selector['models'])} for {len(selected_targets):,} pairs", flush=True)
        details, bases = predict_bases(paths, selected_targets, selector['models'], args.workers,
                                       selector['min_common'], selector['max_neighbors'], args.device)
        features = neighborhood_features(details)
        ratings = predict(bases, features, np.asarray(selector['coefficients']))
        for target, detail, values, rating in zip(selected_targets, details, bases, ratings, strict=True):
            pair = target['user_id'], target['business_id']
            blended[pair] = {'stars': float(rating), 'method': 'linear',
                             'neighbor_count': detail['neighbor_count'],
                             'mean_co_rater_count': detail['mean_co_rater_count'],
                             'weighted_rating_std': detail['weighted_rating_std'],
                             'base_predictions': dict(zip(selector['models'], values.tolist(), strict=True))}
    predictions, detail_rows = [], []
    for user, business in pairs:
        pair = user, business
        result = {'stars': known[pair], 'method': 'training_review'} if pair in known else blended[pair]
        stars = max(1., min(5., result['stars']))
        row = {'user_id': user, 'business_id': business, 'stars': stars}
        predictions.append(row)
        detail_rows.append({**result, **row})
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    for filename, rows in (('predictions.jsonl', predictions), ('prediction_details.jsonl', detail_rows)):
        with (output / filename).open('x') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp17', 'selector': str(args.selector), 'models': selector['models'],
               'targets': str(args.targets), 'shortcut': args.shortcut, 'shortcut_pairs': len(known),
               'shortcut_latest_weight': LATEST_REVIEW_WEIGHT, 'output': str(output.resolve())}
    if args.labels is not None:
        results['metrics'] = evaluate(predictions, read_rows(args.labels))
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
