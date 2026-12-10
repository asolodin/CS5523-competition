"""Train EXP17 on the configured training-derived holdout."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from experiments.exp17.common import ROOT, config, fingerprint, input_fingerprints, input_paths, save_paths
from experiments.exp17.model import fit, neighborhood_features, predict
from src.business_similarity import prepare_cache
from src.ensemble_inputs import predict_bases
from src.evaluation import read_rows
from src.setup_pipeline import SPLIT_FILES, verify_split


def main():
    settings = config()
    options = settings['settings']['exp17']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp17')
    parser.add_argument('--workers', type=int, default=options['workers'])
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default=options['device'])
    parser.add_argument('--without-exp16', action='store_true')
    args = parser.parse_args()

    split = ROOT / settings['split']['path']
    verify_split(split, {name: settings['split'].get(key, '') for name, key in SPLIT_FILES.items()})
    target_path, label_path = split / 'holdout_targets.jsonl', split / 'holdout_ratings.jsonl'
    targets = read_rows(target_path)
    labels = {(row['user_id'], row['business_id']): row['stars'] for row in read_rows(label_path)}
    pairs = [(row['user_id'], row['business_id']) for row in targets]
    if len(set(pairs)) != len(pairs) or set(pairs) != labels.keys():
        raise ValueError('Training holdout targets and labels must contain the same unique pairs')
    include_exp16 = options['include_exp16'] and not args.without_exp16
    models = ['exp1', 'exp3', 'exp10'] + (['exp16'] if include_exp16 else [])
    paths = input_paths(settings)
    prepare_cache(paths['database'], workers=args.workers)
    hashes = input_fingerprints(paths, include_exp16)
    print(f'Computing {", ".join(models)} for {len(pairs):,} training-holdout pairs', flush=True)
    details, bases = predict_bases(paths, targets, models, args.workers,
                                   options['min_common'], options['max_neighbors'], args.device)
    features = neighborhood_features(details)
    ratings = np.asarray([labels[pair] for pair in pairs], dtype=np.float64)
    indices = np.random.default_rng(42).permutation(len(ratings))
    count = round(len(indices) * .2)
    dev, train = indices[:count], indices[count:]
    weights = options['rating_weights']
    trial = fit(bases[train], features[train], ratings[train], weights)
    internal_rmse = float(np.sqrt(np.mean((predict(bases[dev], features[dev], trial) - ratings[dev]) ** 2)))
    coefficients = fit(bases, features, ratings, weights)
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    selector = {'models': models, 'coefficients': coefficients.tolist(), 'rating_weights': weights,
                'min_common': options['min_common'], 'max_neighbors': options['max_neighbors'],
                'training_pairs': len(pairs), 'internal_rmse': internal_rmse,
                'targets_sha256': fingerprint(target_path), 'labels_sha256': fingerprint(label_path),
                'inputs': save_paths(paths), 'fingerprints': hashes}
    (output / 'selector.json').write_text(json.dumps(selector, indent=2) + '\n')
    print(f'Saved selector: {output / "selector.json"}', flush=True)
    print(f'Internal holdout RMSE: {internal_rmse:.6f}', flush=True)


if __name__ == '__main__':
    main()
