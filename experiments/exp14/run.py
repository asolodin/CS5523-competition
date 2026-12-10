#!/usr/bin/env python3
"""Cluster business category embeddings and select a distortion elbow."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
import torch
from faiss.contrib.e_means import Emeans, NumpyEmeans


ROOT = Path(__file__).resolve().parents[2]


def database_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fit(vectors, count, epochs, seed, device):
    options = {'nepochs': epochs, 'seed': seed, 'capture_assignments': False}
    if device.type == 'cuda':
        data = torch.as_tensor(vectors, device=device)
        model = Emeans(vectors.shape[1], count, assignment_backend='triton', **options)
    else:
        data = vectors
        model = NumpyEmeans(vectors.shape[1], count, **options)
    centers, _ = model.train(data)
    centers = torch.as_tensor(centers, dtype=torch.float32, device=device)
    assignments, distances = [], []
    for start in range(0, len(vectors), 4096):
        batch = torch.as_tensor(vectors[start:start + 4096], device=device)
        distance, assignment = torch.cdist(batch, centers).square().min(dim=1)
        assignments.append(assignment.cpu().numpy())
        distances.append(distance.cpu().numpy())
    return centers.cpu().numpy(), np.concatenate(assignments), float(np.mean(np.concatenate(distances)))


def select_elbow(counts, distortions):
    x = np.asarray(counts, dtype=np.float64)
    x = (x - x[0]) / (x[-1] - x[0])
    y = np.asarray(distortions, dtype=np.float64)
    if y[-1] >= y[0]:
        raise ValueError('Distortion did not decrease across the candidate counts')
    bend = (y[0] - y) / (y[0] - y[-1]) - x
    best = int(np.argmax(bend))
    if best in (0, len(counts) - 1) or bend[best] <= 0:
        raise ValueError('No interior elbow found for the candidate counts')
    return best, bend.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp14')
    parser.add_argument('--cluster-counts', type=int, nargs='+', default=[2, 4, 8, 16, 32, 64, 128, 256, 512])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    counts = args.cluster_counts
    if len(counts) < 3 or counts != sorted(set(counts)) or counts[0] < 2 or args.epochs < 1:
        parser.error('Provide at least three increasing cluster counts of 2 or more and positive epochs')

    manifest = json.loads((args.embeddings / 'manifest.json').read_text())
    fingerprint = database_hash(args.database)
    if not manifest['complete'] or manifest['database_sha256'] != fingerprint:
        raise ValueError('Embedding cache does not match the database')
    with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        businesses = list(db.execute('SELECT business_id_num, business_id, name, categories FROM businesses ORDER BY business_id_num'))
    embeddings = np.load(args.embeddings / 'categories.npy', mmap_mode='r')
    if embeddings.shape != (len(businesses), manifest['width']) or any(row[0] != i for i, row in enumerate(businesses)):
        raise ValueError('Business IDs do not match the embedding cache')
    valid = np.linalg.norm(embeddings, axis=1) > 0
    vectors = np.asarray(embeddings[valid], dtype=np.float32)
    if counts[-1] > len(vectors):
        parser.error('Cluster count exceeds the number of available embeddings')
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    output = args.output / f'run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    print(f'Clustering {len(vectors):,} businesses on {device}. Output {output}', flush=True)

    candidates, distortions = [], []
    for count in counts:
        centers, assignments, distortion = fit(vectors, count, args.epochs, args.seed, device)
        candidates.append((centers, assignments))
        distortions.append(distortion)
        print(f'k={count}: mean squared distance {distortion:.6f}', flush=True)
    selected, bend = select_elbow(counts, distortions)
    centers, assignments = candidates[selected]
    labels = np.full(len(businesses), -1, dtype=np.int32)
    labels[valid] = assignments
    np.savez_compressed(output / 'clusters.npz', centers=centers, assignments=labels)

    sizes = Counter(assignments.tolist())
    category_counts = defaultdict(Counter)
    with (output / 'business_clusters.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['business_id_num', 'business_id', 'business_name', 'categories', 'cluster'])
        for (number, business_id, name, categories), label in zip(businesses, labels, strict=True):
            writer.writerow([number, business_id, name, categories, int(label) if label >= 0 else ''])
            if label >= 0:
                category_counts[int(label)].update({value.strip() for value in (categories or '').split(',') if value.strip()})
    summaries = [{'cluster': i, 'businesses': sizes[i],
                  'top_categories': category_counts[i].most_common(5)} for i in range(len(centers))]
    results = {'embedding_model': manifest['model'], 'embedding_revision': manifest['revision'],
               'database_sha256': fingerprint, 'businesses': len(businesses), 'clustered': len(vectors),
               'missing_embeddings': int((~valid).sum()), 'distance': 'squared Euclidean',
               'cluster_counts': counts, 'distortions': distortions, 'elbow_scores': bend,
               'selected_clusters': counts[selected], 'epochs': args.epochs, 'seed': args.seed,
               'device': str(device), 'clusters': summaries, 'artifacts': str(output.resolve())}
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(f'Selected {counts[selected]} clusters. Saved results to {output}', flush=True)


if __name__ == '__main__':
    main()
