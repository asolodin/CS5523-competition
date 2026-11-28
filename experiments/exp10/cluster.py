#!/usr/bin/env python3
"""Fit rating-specific E-means centers to EXP10 pair vectors."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F
from faiss.contrib.e_means import Emeans, NumpyEmeans

from experiments.exp10.model import PairModel
from src.rating_mlp import cache_batch, load_cache


ROOT = Path(__file__).resolve().parents[2]


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def latest_rows(users, businesses, reviews):
    order = np.lexsort((reviews, businesses, users))
    u, b = users[order], businesses[order]
    last = np.r_[(u[1:] != u[:-1]) | (b[1:] != b[:-1]), True]
    return np.sort(order[last])


def select_elbow(counts, distortions):
    x = np.asarray(counts, dtype=np.float64)
    x = (x - x[0]) / (x[-1] - x[0])
    y = np.asarray(distortions, dtype=np.float64)
    if y[-1] >= y[0]:
        raise ValueError('Distortion did not improve across the candidate counts')
    bend = (y[0] - y) / (y[0] - y[-1]) - x
    index = int(np.argmax(bend))
    if index in (0, len(x) - 1) or bend[index] <= 0:
        raise ValueError('No interior elbow in the candidate counts')
    return index


def load_model(checkpoint, device):
    model = PairModel(checkpoint['input_width'], checkpoint['users'], checkpoint['businesses'],
                      checkpoint['vector_width']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()


def encode_pairs(args, checkpoint, device):
    metadata, arrays = load_cache(args.data)
    if metadata != checkpoint['metadata']:
        raise ValueError('Model and training vectors do not match')
    reviews = np.load(args.data / 'review_ids.npy', mmap_mode='r')
    rows = latest_rows(arrays['user_ids'], arrays['business_ids'], reviews)
    output = args.cache / f"pairs-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    vectors = np.lib.format.open_memmap(output / 'vectors.npy', mode='w+', dtype=np.float32,
                                        shape=(len(rows), 256))
    mean = np.asarray(checkpoint['numeric_mean'], dtype=np.float32)
    scale = np.asarray(checkpoint['numeric_scale'], dtype=np.float32)
    model = load_model(checkpoint, device)
    print(f'Encoding {len(rows):,} latest training pairs on {device}', flush=True)
    with torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            features = torch.from_numpy(cache_batch(arrays, batch, mean, scale)).to(device)
            users = torch.as_tensor(np.asarray(arrays['user_ids'][batch]), dtype=torch.long, device=device)
            businesses = torch.as_tensor(np.asarray(arrays['business_ids'][batch]), dtype=torch.long, device=device)
            pair_vectors, _ = model(features, users, businesses)
            vectors[start:start + len(batch)] = F.normalize(pair_vectors, dim=1).cpu().numpy()
            if start % (args.batch_size * 100) == 0:
                print(f'Encoded {start + len(batch):,}/{len(rows):,} pairs', flush=True)
    vectors.flush()
    np.save(output / 'labels.npy', np.asarray(arrays['labels'][rows]))
    np.save(output / 'review_ids.npy', np.asarray(reviews[rows]))
    manifest = {'model_sha256': fingerprint(args.checkpoint), 'database_sha256': checkpoint['database_sha256'],
                'pairs': len(rows), 'normalized': True}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return output


def mean_distortion(vectors, centers, device):
    centers = torch.as_tensor(centers, dtype=torch.float32, device=device)
    total = 0.0
    for start in range(0, len(vectors), 4096):
        batch = torch.as_tensor(vectors[start:start + 4096], dtype=torch.float32, device=device)
        total += torch.cdist(batch, centers).square().min(dim=1).values.sum(dtype=torch.float64).item()
    return total / len(vectors)


def fit(args, cache, device):
    vectors = np.load(cache / 'vectors.npy', mmap_mode='r')
    labels = np.load(cache / 'labels.npy', mmap_mode='r')
    manifest = json.loads((cache / 'manifest.json').read_text())
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    candidates, curves, counts = {}, [], []
    for rating in range(1, 6):
        group = np.asarray(vectors[labels == rating])
        counts.append(len(group))
        data = torch.from_numpy(group).to(device) if device.type == 'cuda' else group
        distortions = []
        for k in args.cluster_counts:
            print(f'Rating {rating}: clustering {len(group):,} pairs with k={k}', flush=True)
            options = {'nepochs': args.epochs, 'seed': args.seed, 'capture_assignments': False}
            model = (Emeans(group.shape[1], k, assignment_backend='triton', **options)
                     if device.type == 'cuda' else NumpyEmeans(group.shape[1], k, **options))
            centers, _ = model.train(data)
            distortion = mean_distortion(data, centers, device)
            print(f'Rating {rating}, k={k}: mean squared distance={distortion:.6f}', flush=True)
            candidates[f'r{rating}_k{k}'] = centers.cpu().numpy() if isinstance(centers, torch.Tensor) else centers
            distortions.append(distortion)
        curves.append(distortions)
    curves = np.asarray(curves, dtype=np.float64)
    np.savez_compressed(output / 'candidates.npz', **candidates, distortions=curves, cluster_counts=args.cluster_counts)
    selected = [args.cluster_counts[select_elbow(args.cluster_counts, curve)] for curve in curves]
    centers = np.concatenate([candidates[f'r{rating}_k{k}'] for rating, k in enumerate(selected, 1)])
    ratings = np.concatenate([np.full(k, rating, dtype=np.int8) for rating, k in enumerate(selected, 1)])
    np.savez_compressed(output / 'centers.npz', centers=centers, ratings=ratings, selected_counts=selected,
                        distortions=curves, candidate_counts=args.cluster_counts, training_counts=counts,
                        model_sha256=manifest['model_sha256'], database_sha256=manifest['database_sha256'])
    print(f'Selected cluster counts {selected}; saved {output / "centers.npz"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/review_features')
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--cache', type=Path, default=ROOT / 'tmp/data/exp10')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp10/clusters')
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--cluster-counts', nargs='+', type=int, default=[16, 32, 64, 128, 256, 512])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or len(args.cluster_counts) < 3 or sorted(set(args.cluster_counts)) != args.cluster_counts or args.cluster_counts[0] < 1:
        parser.error('Use positive batch size and epochs, and at least three increasing positive cluster counts')
    if args.checkpoint is None:
        checkpoints = sorted((ROOT / 'tmp/artifacts/exp10').glob('run-*/model.pt'))
        if not checkpoints:
            parser.error('Train EXP10 first')
        args.checkpoint = checkpoints[-1]
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if fingerprint(args.database) != checkpoint['database_sha256']:
        raise ValueError('Model and database do not match')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = encode_pairs(args, checkpoint, device)
    fit(args, cache, device)


if __name__ == '__main__':
    main()
