#!/usr/bin/env python3
"""Cluster the user and business ID vectors learned by EXP10."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
import torch
from faiss.contrib.e_means import Emeans, NumpyEmeans

ROOT = Path(__file__).resolve().parents[2]


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cluster(vectors, count, epochs, seed, device):
    vectors = np.asarray(vectors, dtype=np.float32)
    options = {'nepochs': epochs, 'seed': seed, 'capture_assignments': False}
    if device.type == 'cuda':
        data = torch.from_numpy(vectors).to(device)
        model = Emeans(vectors.shape[1], count, assignment_backend='triton', **options)
    else:
        data = vectors
        model = NumpyEmeans(vectors.shape[1], count, **options)
    centers, _ = model.train(data)
    centers = torch.as_tensor(centers, dtype=torch.float32, device=device)
    assignments = []
    for start in range(0, len(vectors), 8192):
        batch = torch.as_tensor(vectors[start:start + 8192], device=device)
        assignments.append(torch.cdist(batch, centers).argmin(dim=1).cpu().numpy())
    return centers.cpu().numpy(), np.concatenate(assignments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp8')
    parser.add_argument('--user-clusters', type=int, default=100)
    parser.add_argument('--business-clusters', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    if min(args.user_clusters, args.business_clusters, args.epochs) < 1:
        parser.error('cluster counts and epochs must be positive')
    if args.checkpoint is None:
        checkpoints = sorted((ROOT / 'tmp/artifacts/exp10').glob('run-*/model.pt'))
        if not checkpoints:
            parser.error('Train EXP10 first')
        args.checkpoint = checkpoints[-1]
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    database_hash = fingerprint(args.database)
    if checkpoint['database_sha256'] != database_hash:
        raise ValueError('Checkpoint and database do not match')
    with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = np.asarray([row[0] for row in db.execute('SELECT DISTINCT user_id_num FROM train_review ORDER BY user_id_num')])
        businesses = np.asarray([row[0] for row in db.execute('SELECT DISTINCT business_id_num FROM train_review ORDER BY business_id_num')])
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    state = checkpoint['state_dict']
    print(f'Clustering {len(users):,} users into {args.user_clusters} clusters on {device}', flush=True)
    user_centers, user_labels = cluster(state['user_vectors.weight'][users + 1].numpy(),
                                        args.user_clusters, args.epochs, args.seed, device)
    print(f'Clustering {len(businesses):,} businesses into {args.business_clusters} clusters on {device}', flush=True)
    business_centers, business_labels = cluster(state['business_vectors.weight'][businesses + 1].numpy(),
                                                 args.business_clusters, args.epochs, args.seed, device)
    user_groups = np.full(checkpoint['users'], -1, dtype=np.int32)
    business_groups = np.full(checkpoint['businesses'], -1, dtype=np.int32)
    user_groups[users], business_groups[businesses] = user_labels, business_labels
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    np.savez_compressed(output / 'clusters.npz', user_clusters=user_groups, business_clusters=business_groups,
                        user_centers=user_centers, business_centers=business_centers,
                        database_sha256=database_hash, checkpoint_sha256=fingerprint(args.checkpoint),
                        checkpoint=str(args.checkpoint.resolve()), epochs=args.epochs, seed=args.seed)
    print(f'Saved cluster assignments to {output / "clusters.npz"}', flush=True)


if __name__ == '__main__':
    main()
