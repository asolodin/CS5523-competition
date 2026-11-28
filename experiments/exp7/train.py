#!/usr/bin/env python3
"""Train EXP7's user and business vectors on training reviews."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
import torch

from experiments.exp7.model import RatingFactors

ROOT = Path(__file__).resolve().parents[2]


def train(args):
    with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = db.execute('SELECT MAX(user_id_num) + 1 FROM users').fetchone()[0]
        businesses = db.execute('SELECT MAX(business_id_num) + 1 FROM businesses').fetchone()[0]
        reviews = np.asarray(db.execute('SELECT user_id_num, business_id_num, stars FROM train_review').fetchall(),
                             dtype=np.int32)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    model = RatingFactors(users, businesses, args.dimensions, reviews[:, 2].mean()).to(device)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=args.learning_rate)
    user_ids = torch.as_tensor(reviews[:, 0].copy(), dtype=torch.long, device=device) + 1
    business_ids = torch.as_tensor(reviews[:, 1].copy(), dtype=torch.long, device=device) + 1
    ratings = torch.as_tensor(reviews[:, 2].copy(), dtype=torch.float32, device=device)
    history = []
    print(f'Training {len(reviews):,} reviews on {device}', flush=True)
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(ratings), generator=generator, device=device)
        squared_error = torch.zeros((), device=device, dtype=torch.float64)
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            user, business, user_bias, business_bias = model.components(user_ids[batch], business_ids[batch])
            prediction = model.mean + user_bias + business_bias + (user * business).sum(dim=-1)
            errors = prediction - ratings[batch]
            penalty = (user.square().sum(dim=-1) + business.square().sum(dim=-1)
                       + user_bias.square() + business_bias.square()).mean()
            loss = errors.square().mean() + args.regularization * penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            squared_error += errors.detach().square().sum(dtype=torch.float64)
        rmse = math.sqrt(squared_error.item() / len(ratings))
        history.append(rmse)
        print(f'Epoch {epoch}/{args.epochs}: training RMSE = {rmse:.6f}', flush=True)

    with torch.no_grad():
        for ids, vectors, bias, count in ((user_ids, model.user_vectors, model.user_bias, users),
                                           (business_ids, model.business_vectors, model.business_bias, businesses)):
            unseen = torch.bincount(ids, minlength=count + 1) == 0
            vectors.weight[unseen] = 0
            bias.weight[unseen] = 0
    with args.database.open('rb') as stream:
        database_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    checkpoint = {'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                  'users': users, 'businesses': businesses, 'dimensions': args.dimensions,
                  'mean': float(model.mean), 'database_sha256': database_hash, 'training_reviews': len(reviews),
                  'training': {'epochs': args.epochs, 'batch_size': args.batch_size, 'seed': args.seed,
                               'learning_rate': args.learning_rate, 'regularization': args.regularization,
                               'epoch_rmse': history}}
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    torch.save(checkpoint, output / 'model.pt')
    print(f'Saved model to {output / "model.pt"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp7')
    parser.add_argument('--dimensions', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--regularization', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    if min(args.dimensions, args.epochs, args.batch_size) < 1 or args.learning_rate <= 0 or args.regularization < 0:
        parser.error('dimensions, epochs, batch size, and learning rate must be positive; regularization must be nonnegative')
    train(args)


if __name__ == '__main__':
    main()
