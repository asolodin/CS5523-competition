#!/usr/bin/env python3
"""Train EXP4’s feature-aware selector on the training holdout."""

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
from src.evaluation import read_rows
from experiments.exp4.selector import train


ROOT = Path(__file__).resolve().parents[2]


def project_path(path):
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def file_sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def training_examples(targets_path, labels_path):
    targets = read_rows(targets_path)
    # Align labels by user–business pair rather than relying on the two files having the same order.
    labels = {(row['user_id'], row['business_id']): row['stars'] for row in read_rows(labels_path)}
    pairs = [(row['user_id'], row['business_id']) for row in targets]
    if len(set(pairs)) != len(pairs) or set(pairs) != labels.keys():
        raise ValueError('training targets and labels must contain the same unique pairs')
    return targets, np.asarray([labels[pair] for pair in pairs], dtype=np.float32)


def parse_args(argv=None):
    config = tomllib.loads((ROOT / 'setup.toml').read_text())
    options = config['settings']['exp4']
    split = ROOT / config['split']['path']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / config['stores']['database'])
    parser.add_argument('--data', type=Path, default=ROOT / config['stores']['review_features'])
    parser.add_argument('--exp3-data', type=Path, default=ROOT / config['stores']['full_history'])
    parser.add_argument('--checkpoint', type=Path, default=ROOT / config['selected']['exp3']['checkpoint'])
    parser.add_argument('--pair-checkpoint', type=Path, default=ROOT / config['selected']['exp10']['checkpoint'])
    parser.add_argument('--targets', type=Path, default=split / 'holdout_targets.jsonl')
    parser.add_argument('--labels', type=Path, default=split / 'holdout_ratings.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp4')
    parser.add_argument('--workers', type=int, default=options['workers'])
    parser.add_argument('--epochs', type=int, default=options['epochs'])
    parser.add_argument('--batch-size', type=int, default=options['batch_size'])
    parser.add_argument('--learning-rate', type=float, default=options['learning_rate'])
    parser.add_argument('--seed', type=int, default=options['seed'])
    parser.add_argument('--patience', type=int, default=options['patience'])
    return parser.parse_args(argv)


def main():
    args = parse_args()

    targets, y = training_examples(args.targets, args.labels)
    print(f'Generating base predictions for {len(targets):,} training-holdout pairs', flush=True)

    # The selector learns from the fixed base predictions and EXP3's user and business features.
    pearson, mlp, pair_ratings, x = base_predictions(
        args.database, args.exp3_data, args.checkpoint, args.data, args.pair_checkpoint, targets, args.workers)

    # Prediction columns must have the same EXP1, EXP3, EXP10 order used during inference.
    predictions = np.column_stack(([row['stars'] for row in pearson], mlp, pair_ratings)).astype(np.float32)

    # Reserve 20% of the holdout to select the number of epochs; the random seed makes the split reproducible.
    indices = np.random.default_rng(args.seed).permutation(len(y))
    count = round(len(y) * 0.2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    training = {'seed': args.seed, 'patience': args.patience, 'batch_size': args.batch_size,
                'learning_rate': args.learning_rate}

    # Early stopping chooses an epoch on the internal split; this first model is not the saved model.
    _, best_epoch, dev_rmse, history = train(x, predictions, y, indices[count:], args.epochs,
                                             device, dev=indices[:count], **training)
    print(f'Best epoch {best_epoch}, internal RMSE {dev_rmse:.6f}', flush=True)

    # Start again and train on the complete holdout for the selected number of epochs.
    model, _, _, _ = train(x, predictions, y, np.arange(len(y)), best_epoch, device, **training)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)

    # Save the selector weights plus the artifact fingerprints needed to reproduce its inputs.
    torch.save({'state_dict': model.cpu().state_dict(), 'feature_width': x.shape[1]}, output / 'selector.pt')
    selector = {'models': ['exp1', 'exp3', 'exp10'], 'type': 'mlp', 'selector_checkpoint': 'selector.pt',
                'training_pairs': len(targets), 'best_epoch': best_epoch, 'internal_rmse': dev_rmse,
                'internal_history': history, 'mlp_checkpoint': project_path(args.checkpoint),
                'mlp_sha256': file_sha256(args.checkpoint), 'pair_checkpoint': project_path(args.pair_checkpoint),
                'pair_sha256': file_sha256(args.pair_checkpoint), 'exp3_data': project_path(args.exp3_data),
                'pair_data': project_path(args.data), 'database_sha256': file_sha256(args.database)}
    (output / 'selector.json').write_text(json.dumps(selector, indent=2) + '\n')
    print(f'Saved selector to {output / "selector.json"}')


if __name__ == '__main__':
    main()
