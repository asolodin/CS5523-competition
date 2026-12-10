#!/usr/bin/env python3
"""Evaluate a trained EXP15 model using previously collected review pools."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import lightgbm as lgb
import numpy as np

from experiments.exp15.features import FEATURE_NAMES, pool_features
from src.evaluation import evaluate, read_rows


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--pools', type=Path, required=True)
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp15')
    args = parser.parse_args()
    model = lgb.Booster(model_file=str(args.model))
    if model.feature_name() != list(FEATURE_NAMES):
        raise ValueError('Model features do not match EXP15')
    cases = read_rows(args.pools)
    features = np.asarray([pool_features(case) for case in cases], dtype=np.float32)
    corrections = model.predict(features, num_threads=1)
    predictions = [{'user_id': case['user_id'], 'business_id': case['business_id'],
                    'stars': case['baseline'] + float(correction)}
                   for case, correction in zip(cases, corrections, strict=True)]
    heuristic = [{'user_id': case['user_id'], 'business_id': case['business_id'],
                  'stars': case.get('heuristic_stars', case['stars'])} for case in cases]
    baseline = [{'user_id': case['user_id'], 'business_id': case['business_id'],
                 'stars': case['baseline']} for case in cases]
    pairs = {(case['user_id'], case['business_id']) for case in cases}
    labels = [row for row in read_rows(args.labels) if (row['user_id'], row['business_id']) in pairs]
    name = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / name
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('w') as stream:
        for row in predictions:
            stream.write(json.dumps(row) + '\n')
    summary = {'model': str(args.model.resolve()), 'pools': str(args.pools.resolve()),
               'labels': str(args.labels.resolve()), 'metrics': evaluate(predictions, labels),
               'heuristic_metrics': evaluate(heuristic, labels), 'baseline_metrics': evaluate(baseline, labels),
               'output': str(output.resolve())}
    (output / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
