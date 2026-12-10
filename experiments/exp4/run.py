#!/usr/bin/env python3
"""Predict ratings using the EXP4 blend."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tomllib
from uuid import uuid4

import numpy as np
import torch

from experiments.exp4.predictors import base_predictions
from experiments.exp4.selector import Selector, predict
from src.evaluation import evaluate, read_rows
from src.review_shortcut import LATEST_REVIEW_WEIGHT, shortcut_ratings


ROOT = Path(__file__).resolve().parents[2]


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv=None):
    config = tomllib.loads((ROOT / 'setup.toml').read_text())
    selected = config['selected'].get('exp4', {}).get('checkpoint')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / config['stores']['database'])
    parser.add_argument('--data', type=Path, help='EXP10 feature cache')
    parser.add_argument('--exp3-data', type=Path, help='EXP3 feature cache')
    parser.add_argument('--selector', type=Path, default=ROOT / selected if selected else None)
    parser.add_argument('--checkpoint', type=Path, help='EXP3 checkpoint override')
    parser.add_argument('--pair-checkpoint', type=Path, help='EXP10 checkpoint override')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--no-shortcut', dest='shortcut', action='store_false', default=True)
    parser.add_argument('--workers', type=int, default=config['settings']['exp4']['workers'])
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp4')
    args = parser.parse_args(argv)
    allowed = (ROOT / 'tmp/evaluation', ROOT / 'experiments/exp4/results')
    if not any(args.output.resolve().is_relative_to(path.resolve()) for path in allowed):
        parser.error('output must be inside tmp/evaluation or experiments/exp4/results')
    return args


def load_selector(args):
    if args.selector is None:
        raise ValueError('select a trained EXP4 checkpoint in setup.toml or pass --selector')
    selector = json.loads(args.selector.read_text())
    if selector.get('type') != 'mlp':
        raise ValueError('EXP4 requires an MLP selector')
    # The selector records the base-model artifacts it was trained with; CLI options can override their locations.
    paths = {'exp3_data': args.exp3_data or project_path(selector['exp3_data']),
             'pair_data': args.data or project_path(selector['pair_data']),
             'checkpoint': args.checkpoint or project_path(selector['mlp_checkpoint']),
             'pair_checkpoint': args.pair_checkpoint or project_path(selector['pair_checkpoint'])}
    inputs = ((paths['checkpoint'], selector['mlp_sha256']), (args.database, selector['database_sha256']),
              (paths['pair_checkpoint'], selector['pair_sha256']))
    # Check content, not just paths, so a selector is not paired with different training data or weights.
    for path, expected in inputs:
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f'{path} differs from the selector training input')
    return selector, paths


def predict_blends(args, selector, paths, targets):
    # When every pair uses the shortcut, the base models do not need to be loaded.
    if not targets:
        return {}
    # Each experiment initializes itself; EXP3 also supplies the feature vectors used by the selector.
    pearson, mlp, pair_ratings, inputs = base_predictions(
        args.database, paths['exp3_data'], paths['checkpoint'],
        paths['pair_data'], paths['pair_checkpoint'], targets, args.workers)
    # Keep this column order consistent with selector training: EXP1, EXP3, then EXP10.
    bases = np.column_stack(([row['stars'] for row in pearson], mlp, pair_ratings)).astype(np.float32)
    # Load the selector separately from the base models and use the GPU when available.
    state = torch.load(args.selector.parent / selector['selector_checkpoint'], map_location='cpu', weights_only=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Selector(state['feature_width'], bases.shape[1]).to(device)
    model.load_state_dict(state['state_dict'])
    ratings, weights = predict(model, inputs, bases, device)
    # Keep the base scores, neighbor count, and weights for inspection alongside each blended rating.
    return {(target['user_id'], target['business_id']):
            {'stars': float(rating), 'method': 'blend', 'neighbor_count': detail['neighbor_count'],
             'pearson': detail['stars'], 'mlp': mlp_rating, 'exp10': pair_rating, 'weights': weight.tolist()}
            for target, detail, mlp_rating, pair_rating, rating, weight in
            zip(targets, pearson, mlp, pair_ratings, ratings, weights, strict=True)}


def main():
    args = parse_args()
    selector, paths = load_selector(args)
    targets = read_rows(args.targets)
    pairs = [(row['user_id'], row['business_id']) for row in targets]
    # Known pairs bypass the selector: one review is used directly; repeated reviews use the 80/20 shortcut.
    known = shortcut_ratings(args.database, pairs) if args.shortcut else {}
    # Only pairs without a shortcut need the comparatively expensive base-model predictions.
    selected = [row for row in targets if (row['user_id'], row['business_id']) not in known]
    blended = predict_blends(args, selector, paths, selected)
    predictions = []
    for user, business in pairs:
        pair = (user, business)
        result = {'stars': known[pair], 'method': 'training_review'} if pair in known else blended[pair]
        # Both prediction paths are constrained to the allowed 1–5 rating range.
        result['stars'] = max(1.0, min(5.0, result['stars']))
        predictions.append({'user_id': user, 'business_id': business, **result})
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    # Write the submission fields separately from diagnostics; a new run directory preserves previous results.
    with (output / 'predictions.jsonl').open('x') as destination, (output / 'prediction_details.jsonl').open('x') as details:
        for row in predictions:
            destination.write(json.dumps({key: row[key] for key in ('user_id', 'business_id', 'stars')}) + '\n')
            details.write(json.dumps(row) + '\n')
    results = {'experiment': 'exp4', 'selector': str(args.selector), 'targets': str(args.targets),
               'shortcut': args.shortcut, 'shortcut_pairs': len(known),
               'shortcut_latest_weight': LATEST_REVIEW_WEIGHT, 'output': str(output.resolve())}
    # Labels are optional: evaluate when available, or produce predictions alone.
    if args.labels is not None:
        results['metrics'] = evaluate(predictions, read_rows(args.labels))
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
