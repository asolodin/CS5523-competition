#!/usr/bin/env python3
"""Encode businesses by distance to the EXP14 category cluster centers."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parents[2]


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--clusters', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/data/exp14/category_distances')
    args = parser.parse_args()
    if args.clusters is None:
        available = sorted((ROOT / 'tmp/artifacts/exp14').glob('run-*/clusters.npz'))
        if not available:
            parser.error('Run EXP14 clustering first or provide --clusters')
        args.clusters = available[-1]

    manifest = json.loads((args.embeddings / 'manifest.json').read_text())
    cluster_info = json.loads((args.clusters.parent / 'results.json').read_text())
    if not manifest['complete'] or manifest['database_sha256'] != cluster_info['database_sha256']:
        raise ValueError('Category embeddings and clusters must use the same database')
    embeddings_path = args.embeddings / 'categories.npy'
    embeddings = np.load(embeddings_path, mmap_mode='r')
    with np.load(args.clusters) as data:
        centers = data['centers']
        assignments = data['assignments']
    if embeddings.shape != (len(assignments), centers.shape[1]) or len(centers) != cluster_info['selected_clusters']:
        raise ValueError('Embedding and cluster dimensions do not match')
    present = np.linalg.norm(embeddings, axis=1) > 0
    if not np.array_equal(present, assignments >= 0):
        raise ValueError('Cluster assignments and available category embeddings do not match')

    distances = np.zeros((len(embeddings), len(centers)), dtype=np.float32)
    available = np.flatnonzero(present)
    for start in range(0, len(available), 1024):
        rows = available[start:start + 1024]
        distances[rows] = cdist(embeddings[rows], centers, metric='euclidean')
    mismatched = int(np.count_nonzero(distances[present].argmin(axis=1) != assignments[present]))

    output = args.output / f'run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    np.save(output / 'distances.npy', distances)
    np.save(output / 'has_categories.npy', present)
    result = {
        'shape': list(distances.shape),
        'dtype': str(distances.dtype),
        'row_index': 'business_id_num',
        'column_index': 'cluster center index',
        'distance': 'Euclidean distance',
        'missing_categories': 'zero-filled distances; has_categories.npy is false',
        'missing_count': int((~present).sum()),
        'nearest_center_assignment_mismatches': mismatched,
        'database_sha256': manifest['database_sha256'],
        'embeddings': str(embeddings_path.resolve()),
        'embeddings_sha256': fingerprint(embeddings_path),
        'clusters': str(args.clusters.resolve()),
        'clusters_sha256': fingerprint(args.clusters),
    }
    (output / 'metadata.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'Output: {output.resolve()}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
