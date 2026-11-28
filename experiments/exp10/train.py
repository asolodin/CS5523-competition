#!/usr/bin/env python3
"""Train EXP10's ID vectors and pair encoder from the training split."""

import argparse
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from experiments.exp10.model import PairModel, ordinal_loss
from src.rating_mlp import cache_batch, load_cache, normalization
from src.review_features import prepare


ROOT = Path(__file__).resolve().parents[2]


def train(args):
    if not args.data.exists():
        args.data.parent.mkdir(parents=True, exist_ok=True)
        prepare(args.database, args.data)
    metadata, arrays = load_cache(args.data)
    with args.database.open('rb') as stream:
        database_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if metadata['database_sha256'] != database_hash:
        raise ValueError('Training vectors and database do not match')
    count = metadata['training_rows']
    mean, scale = normalization(arrays, count)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    width = len(mean) + arrays['business_vectors'].shape[1]
    users, businesses = len(arrays['user_vectors']), len(arrays['business_vectors'])
    model = PairModel(width, users, businesses, args.vector_width, args.id_dropout).to(device)
    dense = list(model.encoder.parameters()) + list(model.rating_head.parameters())
    sparse = [model.user_vectors.weight, model.business_vectors.weight,
              model.user_bias.weight, model.business_bias.weight]
    optimizers = (torch.optim.Adam(dense, lr=args.learning_rate),
                  torch.optim.SparseAdam(sparse, lr=args.learning_rate))
    history = []
    print(f'Training {count:,} reviews on {device}', flush=True)
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(count)
        mse_sum = contrastive_sum = 0.0
        for start in range(0, count, args.batch_size):
            batch = order[start:start + args.batch_size]
            features = torch.from_numpy(cache_batch(arrays, batch, mean, scale)).to(device)
            user = torch.as_tensor(np.asarray(arrays['user_ids'][batch]), dtype=torch.long, device=device)
            business = torch.as_tensor(np.asarray(arrays['business_ids'][batch]), dtype=torch.long, device=device)
            rating = torch.as_tensor(np.asarray(arrays['labels'][batch], dtype=np.float32), device=device)
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            vectors, prediction = model(features, user, business)
            mse = (prediction - rating).square().mean()
            contrastive = ordinal_loss(vectors, rating, args.temperature)
            (mse + args.contrastive_weight * contrastive).backward()
            for optimizer in optimizers:
                optimizer.step()
            mse_sum += mse.item() * len(batch)
            contrastive_sum += contrastive.item() * len(batch)
        mse = mse_sum / count
        contrastive = contrastive_sum / count
        history.append({'rmse': math.sqrt(mse), 'contrastive': contrastive,
                        'loss': mse + args.contrastive_weight * contrastive})
        result = history[-1]
        print(f"Epoch {epoch}/{args.epochs}: RMSE={result['rmse']:.6f} "
              f"contrastive={result['contrastive']:.6f} loss={result['loss']:.6f}", flush=True)

    with torch.no_grad():
        for ids, embedding, bias, slots in ((arrays['user_ids'], model.user_vectors, model.user_bias, users),
                                            (arrays['business_ids'], model.business_vectors, model.business_bias, businesses)):
            unseen = torch.as_tensor(np.flatnonzero(np.bincount(ids, minlength=slots) == 0) + 1,
                                     dtype=torch.long, device=device)
            embedding.weight[unseen] = 0
            bias.weight[unseen] = 0
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    checkpoint = {'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                  'metadata': metadata, 'input_width': width, 'users': users, 'businesses': businesses,
                  'vector_width': args.vector_width, 'numeric_mean': mean.tolist(), 'numeric_scale': scale.tolist(),
                  'uses_business_stars': False, 'database_sha256': database_hash,
                  'training': {'epochs': args.epochs, 'batch_size': args.batch_size, 'seed': args.seed,
                               'learning_rate': args.learning_rate, 'contrastive_weight': args.contrastive_weight,
                               'temperature': args.temperature, 'id_dropout': args.id_dropout, 'history': history}}
    torch.save(checkpoint, output / 'model.pt')
    print(f'Saved model to {output / "model.pt"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/review_features')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp10')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--vector-width', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--contrastive-weight', type=float, default=0.1)
    parser.add_argument('--id-dropout', type=float, default=0.3)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.vector_width) < 1 or min(args.learning_rate, args.temperature) <= 0 or args.contrastive_weight < 0:
        parser.error('epochs, batch size, width, learning rate, and temperature must be positive; weight must be nonnegative')
    if not 0 <= args.id_dropout <= 1:
        parser.error('ID dropout must be between 0 and 1')
    train(args)


if __name__ == '__main__':
    main()
