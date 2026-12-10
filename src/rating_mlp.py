#!/usr/bin/env python3
"""Train the EXP3 MLP using cached training vectors."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from src.review_features import business_star_vectors, prepare

ROOT = Path(__file__).resolve().parents[1]


class RatingMLP(nn.Module):
    def __init__(self, input_width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_width, 256), nn.ReLU(),
                                    nn.Linear(256, 128), nn.ReLU(),
                                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, inputs):
        return self.layers(inputs).squeeze(-1)


def load_cache(path):
    metadata = json.loads((path / 'metadata.json').read_text())
    names = ('user_vectors', 'business_vectors', 'user_ids', 'business_ids', 'labels',
             'user_history', 'business_history')
    arrays = {name: np.load(path / f'{name}.npy', mmap_mode='r') for name in names}
    stars_path = path / 'business_stars.npy'
    if stars_path.is_file():
        arrays['business_stars'] = np.load(stars_path, mmap_mode='r')
    else:
        database = Path(metadata['database'])
        if not database.is_absolute():
            database = ROOT / database
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            arrays['business_stars'] = business_star_vectors(db, len(arrays['business_vectors']))
    return metadata, arrays


def numeric_features(arrays, indices, include_business_stars=False):
    users = arrays['user_ids'][indices]
    columns = [arrays['user_vectors'][users], arrays['user_history'][indices], arrays['business_history'][indices]]
    if include_business_stars:
        columns.append(arrays['business_stars'][arrays['business_ids'][indices]])
    return np.concatenate(columns, axis=1).astype(np.float32)


def normalization(arrays, count, batch_size=8192, include_business_stars=False):
    width = arrays['user_vectors'].shape[1] + 24 + (2 if include_business_stars else 0)
    total = np.zeros(width, dtype=np.float64)
    squares = np.zeros_like(total)
    for start in range(0, count, batch_size):
        values = numeric_features(arrays, slice(start, min(start + batch_size, count)), include_business_stars)
        total += values.sum(axis=0, dtype=np.float64)
        squares += np.square(values, dtype=np.float64).sum(axis=0)
    mean = total / count
    scale = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    scale[scale < 1e-12] = 1
    return mean.astype(np.float32), scale.astype(np.float32)


def input_vectors(user_static, business_static, user_history, business_history, mean, scale, business_stars=None):
    columns = [user_static, user_history, business_history]
    if business_stars is not None:
        columns.append(business_stars)
    numeric = np.concatenate(columns, axis=1)
    numeric = (numeric - mean) / scale
    user_width = user_static.shape[1] + user_history.shape[1]
    return np.concatenate((numeric[:, :user_width], business_static, numeric[:, user_width:]), axis=1).astype(np.float32)


def cache_batch(arrays, indices, mean, scale, include_business_stars=False):
    stars = arrays['business_stars'][arrays['business_ids'][indices]] if include_business_stars else None
    return input_vectors(arrays['user_vectors'][arrays['user_ids'][indices]],
                         arrays['business_vectors'][arrays['business_ids'][indices]],
                         arrays['user_history'][indices], arrays['business_history'][indices], mean, scale, stars)


def train(cache, output, epochs, batch_size, seed, learning_rate):
    metadata, arrays = load_cache(cache)
    count = metadata['training_rows']
    mean, scale = normalization(arrays, count, include_business_stars=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    width = len(mean) + arrays['business_vectors'].shape[1]
    model = RatingMLP(width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    print(f'Training {count:,} reviews on {device}', flush=True)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(count)
        squared_error = 0.0
        for start in range(0, count, batch_size):
            indices = order[start:start + batch_size]
            inputs = torch.from_numpy(cache_batch(arrays, indices, mean, scale, include_business_stars=True)).to(device)
            labels = torch.from_numpy(np.asarray(arrays['labels'][indices], dtype=np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True)
            errors = model(inputs) - labels
            loss = torch.sqrt(errors.square().mean() + 1e-8)
            loss.backward()
            optimizer.step()
            squared_error += errors.detach().square().sum().item()
        rmse = math.sqrt(squared_error / count)
        history.append(rmse)
        print(f'Epoch {epoch}/{epochs}: training RMSE = {rmse:.6f}', flush=True)
    checkpoint = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  'input_width': width, 'numeric_mean': mean.tolist(), 'numeric_scale': scale.tolist(),
                  'metadata': metadata, 'uses_business_stars': True,
                  'training': {'epochs': epochs, 'batch_size': batch_size,
                  'seed': seed, 'learning_rate': learning_rate, 'epoch_rmse': history}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as destination:
        torch.save(checkpoint, destination)
    print(f'Saved {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/exp3/full_history')
    parser.add_argument('--database', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp3_full_history')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not args.data.exists():
        prepare(args.database or ROOT / 'tmp/sqlite/yelp.sqlite3', args.data, full_history=True)
    elif args.database is not None:
        metadata = json.loads((args.data / 'metadata.json').read_text())
        with args.database.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if digest != metadata['database_sha256']:
            raise ValueError('Training cache and selected database do not match')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / 'full' / f'run-{timestamp}-{uuid4().hex[:8]}' / 'model.pt'
    train(args.data, output, args.epochs, args.batch_size, args.seed, args.learning_rate)


if __name__ == '__main__':
    main()
