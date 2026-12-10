#!/usr/bin/env python3
"""Build user vectors for each reviewed EXP14 business cluster."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
from uuid import uuid4

import numpy as np

from src.build_yelp_db import FEATURES
from src.review_features import HISTORY_FEATURES, History


ROOT = Path(__file__).resolve().parents[2]
VOTE_NAMES = ('useful', 'funny', 'cool')


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def decode_user(blob):
    return (np.frombuffer(blob, dtype='<u2').astype('<u4') << 16).view('<f4')


def review_votes(blob, overflow):
    values = list(struct.unpack('3b', blob))
    if overflow:
        for name, count in json.loads(overflow).items():
            values[VOTE_NAMES.index(name)] = count
    return values


class ClusterHistory:
    def __init__(self):
        self.history = History()
        self.votes = [0, 0, 0]

    def update(self, business, rating, votes):
        self.history.update(business, rating)
        for index, count in enumerate(votes):
            self.votes[index] += count

    def vector(self, metadata):
        history = self.history.features(None)
        features = metadata.copy()
        features[FEATURES.index('review_count')] = history[0]
        features[FEATURES.index('average_stars')] = history[1]
        for name, count in zip(VOTE_NAMES, self.votes, strict=True):
            features[FEATURES.index(name)] = count
        return np.concatenate((features, np.asarray(history, dtype=np.float32)))


def prepare(database, clusters_path, output_parent):
    cluster_metadata = json.loads((clusters_path.parent / 'results.json').read_text())
    database_sha256 = fingerprint(database)
    if database_sha256 != cluster_metadata['database_sha256']:
        raise ValueError('Business clusters and training database do not match')
    with np.load(clusters_path) as cluster_data:
        clusters = cluster_data['assignments']
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        user_rows = list(db.execute('SELECT user_id_num, features FROM users ORDER BY user_id_num'))
        if any(number != index for index, (number, _) in enumerate(user_rows)):
            raise ValueError('User IDs are not contiguous')
        business_count = db.execute('SELECT count(*) FROM businesses').fetchone()[0]
        if len(clusters) != business_count:
            raise ValueError('Cluster assignments and business counts do not match')
        users = np.stack([decode_user(blob) for _, blob in user_rows]).astype(np.float32)
        histories = {}
        global_histories = {}
        unassigned_reviews = review_count = 0
        rows = db.execute('''SELECT user_id_num, business_id_num, stars, votes, vote_overflow
                             FROM train_review ORDER BY julianday(date), review_id_num''')
        for user, business, rating, votes_blob, overflow in rows:
            review_count += 1
            global_histories.setdefault(user, History()).update(business, rating)
            cluster = int(clusters[business])
            if cluster < 0:
                unassigned_reviews += 1
                continue
            key = user, cluster
            if key not in histories:
                histories[key] = ClusterHistory()
            histories[key].update(business, rating, review_votes(votes_blob, overflow))
        db.commit()
    if fingerprint(database) != database_sha256:
        raise ValueError('Training database changed while generating vectors')

    keys = sorted(histories)
    user_ids = np.asarray([user for user, _ in keys], dtype=np.int32)
    cluster_ids = np.asarray([cluster for _, cluster in keys], dtype=np.int16)
    vectors = np.empty((len(keys), len(FEATURES) + len(HISTORY_FEATURES)), dtype=np.float32)
    for index, (user, cluster) in enumerate(keys):
        vectors[index] = histories[user, cluster].vector(users[user])
    counts = np.bincount(user_ids, minlength=len(users))
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    global_vectors = np.zeros((len(users), vectors.shape[1]), dtype=np.float32)
    global_vectors[:, :len(FEATURES)] = users
    for user, history in global_histories.items():
        global_vectors[user, len(FEATURES):] = history.features(None)

    output = output_parent / f'run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    np.save(output / 'vectors.npy', vectors)
    np.save(output / 'user_ids.npy', user_ids)
    np.save(output / 'cluster_ids.npy', cluster_ids)
    np.save(output / 'user_offsets.npy', offsets)
    np.save(output / 'global_vectors.npy', global_vectors)
    metadata = {
        'database_sha256': database_sha256,
        'clusters': str(clusters_path.resolve()),
        'clusters_sha256': fingerprint(clusters_path),
        'training_reviews': review_count,
        'reviews_without_cluster': unassigned_reviews,
        'users': len(users),
        'user_cluster_vectors': len(keys),
        'vector_width': vectors.shape[1],
        'user_features': list(FEATURES),
        'history_features': list(HISTORY_FEATURES),
        'cluster_specific_user_features': ['review_count', 'average_stars', *VOTE_NAMES],
        'global_user_features': [name for name in FEATURES if name not in {'review_count', 'average_stars', *VOTE_NAMES}],
        'history_window': 10,
        'history_order': 'review date, then review_id_num',
        'scope': 'full training histories, with no target-pair exclusion',
        'fallback': 'global_vectors.npy indexed by user_id_num',
        'normalization': 'none',
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Output: {output.resolve()}')
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--clusters', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/data/exp14/user_cluster_vectors')
    args = parser.parse_args()
    if args.clusters is None:
        available = sorted((ROOT / 'tmp/artifacts/exp14').glob('run-*/clusters.npz'))
        if not available:
            parser.error('Run EXP14 clustering first or provide --clusters')
        args.clusters = available[-1]
    prepare(args.database, args.clusters, args.output)


if __name__ == '__main__':
    main()
