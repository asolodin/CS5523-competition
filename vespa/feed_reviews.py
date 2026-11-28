#!/usr/bin/env python3
"""Feed training reviews and their vectors into the Vespa LTR index."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np
import requests
from filelock import FileLock

from vespa import setup
from vespa.corpus import Corpus
from vespa.prepare_embeddings import database_hash, save_manifest


ROOT = Path(__file__).resolve().parents[1]
LOCAL = threading.local()


def document(corpus, row, friend_counts):
    number, user, business = row['review_id_num'], row['user_id_num'], row['business_id_num']
    place = corpus.businesses[business]
    user_hist = corpus.user_hist[user]
    business_hist = corpus.business_hist[business]
    attributes = np.frombuffer(place['attributes'], dtype=np.int8).astype(np.float32)
    overflow = json.loads(row['vote_overflow']) if row['vote_overflow'] else {}
    votes = np.frombuffer(row['votes'], dtype=np.int8)
    counts = {name: int(overflow.get(name, votes[position]))
              for position, name in enumerate(('useful', 'funny', 'cool'))}
    user_count, business_count = int(user_hist.sum()), int(business_hist.sum())
    return {
        'review_id_num': number, 'user_id_num': user, 'business_id_num': business,
        'stars': row['stars'], **counts, 'date_day': (date.fromisoformat(row['date'][:10]) - date(1970, 1, 1)).days,
        'text': row['text'], 'business_name': place['name'] or '', 'business_categories': place['categories'] or '',
        'business_stars': place['stars'] if place['stars'] is not None else 0,
        'is_open': row['is_open'] if row['is_open'] is not None else -1,
        'friend_count': friend_counts[user], 'reviewer_count': user_count,
        'reviewer_mean': float(user_hist @ np.arange(1, 6) / user_count) if user_count else 0,
        'reviewer_hist': {'values': user_hist.astype(float).tolist()},
        'business_count': business_count,
        'business_mean': float(business_hist @ np.arange(1, 6) / business_count) if business_count else 0,
        'business_hist': {'values': business_hist.astype(float).tolist()},
        'attribute_values': {'values': attributes.tolist()},
        'attribute_known': {'values': (attributes != -128).astype(float).tolist()},
        'category_embedding': {'values': np.asarray(corpus.categories[business], dtype=np.float32).tolist()},
        'review_embedding': {'values': np.asarray(corpus.reviews[number], dtype=np.float32).tolist()},
    }


def put_document(endpoint, fields):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    url = f'{endpoint}/document/v1/exp6/ltr_review/docid/{fields["review_id_num"]}'
    for attempt in range(5):
        try:
            response = LOCAL.session.post(url, json={'fields': fields}, timeout=(5, 90))
            if response.status_code in (429, 500, 502, 503, 504):
                response.raise_for_status()
            if not response.ok:
                raise ValueError(f'Vespa rejected review {fields["review_id_num"]}: {response.text}')
            return
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def audit_samples(corpus, endpoint, friend_counts):
    count = corpus.connection.execute('SELECT count(*) FROM train_review').fetchone()[0]
    offsets = np.linspace(0, count - 1, num=min(count, 100), dtype=np.int64)
    scalar_fields = ('review_id_num', 'user_id_num', 'business_id_num', 'stars', 'useful', 'funny', 'cool',
                     'date_day', 'text', 'business_name', 'business_categories', 'is_open', 'friend_count',
                     'reviewer_count', 'business_count')
    tensor_fields = ('reviewer_hist', 'business_hist', 'attribute_values', 'attribute_known',
                     'category_embedding', 'review_embedding')
    for offset in offsets:
        row = corpus.connection.execute('SELECT * FROM train_review ORDER BY review_id_num LIMIT 1 OFFSET ?',
                                        (int(offset),)).fetchone()
        expected = document(corpus, row, friend_counts)
        url = f'{endpoint}/document/v1/exp6/ltr_review/docid/{row["review_id_num"]}'
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        actual = response.json()['fields']
        for name in scalar_fields:
            if actual[name] != expected[name]:
                raise ValueError(f'Indexed review {row["review_id_num"]} differs in {name}')
        for name in ('business_stars', 'reviewer_mean', 'business_mean'):
            if not np.isclose(actual[name], expected[name], rtol=1e-6, atol=1e-6):
                raise ValueError(f'Indexed review {row["review_id_num"]} differs in {name}')
        for name in tensor_fields:
            if not np.allclose(actual[name]['values'], expected[name]['values'], rtol=0.01, atol=1e-5):
                raise ValueError(f'Indexed review {row["review_id_num"]} differs in {name}')
    print(f'Checked {len(offsets)} indexed reviews against the training database', flush=True)


def feed(args):
    index = setup.index_path(args.index_dir)
    container = setup.managed_container(args.name)
    labels = container['Config']['Labels']
    if not container['State']['Running'] or labels['competition2.index'] != str(index):
        raise ValueError('The selected container must be running with the selected index')
    endpoint = f'http://127.0.0.1:{labels["competition2.query_port"]}'
    corpus = Corpus(args.database, args.embeddings)
    metadata = json.loads((index / 'metadata.json').read_text())
    fingerprint = database_hash(args.database)
    with (args.embeddings / 'manifest.json').open('rb') as source:
        embedding_fingerprint = hashlib.file_digest(source, 'sha256').hexdigest()
    checkpoint_path = index / 'feed.json'
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        if (checkpoint['database_sha256'] != fingerprint or checkpoint['index_id'] != metadata['id']
                or checkpoint.get('embeddings_sha256') != embedding_fingerprint):
            raise ValueError('Feed checkpoint does not match the index or training database')
    else:
        response = requests.get(f'{endpoint}/search/', params={
            'yql': 'select * from ltr_review where true', 'hits': 0}, timeout=30)
        response.raise_for_status()
        if response.json()['root']['fields']['totalCount']:
            raise ValueError('LTR index contains reviews but has no feed checkpoint')
        checkpoint = {'database_sha256': fingerprint, 'index_id': metadata['id'], 'embeddings_sha256': embedding_fingerprint,
                      'last_review_id': -1, 'count': 0, 'complete': False}
        save_manifest(checkpoint_path, checkpoint)
    expected_count = corpus.connection.execute('SELECT count(*) FROM train_review').fetchone()[0]
    friends = dict(corpus.connection.execute('SELECT user_id_num, friend_count FROM users'))
    if checkpoint['complete']:
        if checkpoint['count'] != expected_count:
            raise ValueError('Feed checkpoint has the wrong training review count')
        setup.wait_for_document_count(endpoint, expected_count)
        audit_samples(corpus, endpoint, friends)
        print('Training review feed is already complete')
        corpus.close()
        return
    cursor = corpus.connection.execute('SELECT * FROM train_review WHERE review_id_num > ? ORDER BY review_id_num',
                                       (checkpoint['last_review_id'],))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while rows := cursor.fetchmany(args.batch_size):
            fields = [document(corpus, row, friends) for row in rows]
            list(pool.map(lambda value: put_document(endpoint, value), fields))
            checkpoint['last_review_id'] = rows[-1]['review_id_num']
            checkpoint['count'] += len(rows)
            save_manifest(checkpoint_path, checkpoint)
            print(f"Indexed {checkpoint['count']:,} training reviews", flush=True)
    if checkpoint['count'] != expected_count:
        raise ValueError('Feed did not process every training review')
    setup.wait_for_document_count(endpoint, expected_count)
    audit_samples(corpus, endpoint, friends)
    checkpoint['complete'] = True
    save_manifest(checkpoint_path, checkpoint)
    corpus.close()
    print(f'Feed complete: {checkpoint_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1:
        parser.error('workers and batch size must be positive')
    lock_dir = ROOT / 'tmp/vespa'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_dir / 'setup.lock', timeout=0):
        feed(args)


if __name__ == '__main__':
    main()
