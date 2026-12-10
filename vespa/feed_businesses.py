#!/usr/bin/env python3
"""Feed business documents and category vectors into Vespa."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time

import numpy as np
import requests
from filelock import FileLock

from vespa import setup
from vespa.prepare_embeddings import database_hash, save_manifest

ROOT = Path(__file__).resolve().parents[1]
LOCAL = threading.local()


def document(row, categories):
    number, name, category, attributes = row
    values = np.frombuffer(attributes, dtype=np.int8).astype(float)
    return {'business_id_num': number, 'business_name': name or '', 'business_categories': category or '',
            'attribute_values': {'values': values.tolist()},
            'attribute_known': {'values': (values != -128).astype(float).tolist()},
            'category_embedding': {'values': categories[number].astype(float).tolist()}}


def put_document(endpoint, fields):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    url = f'{endpoint}/document/v1/exp5/business/docid/{fields["business_id_num"]}'
    for attempt in range(5):
        try:
            response = LOCAL.session.post(url, json={'fields': fields}, timeout=(5, 90))
            response.raise_for_status()
            return
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def wait_for_count(endpoint, expected, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = requests.get(endpoint + '/search/', params={'yql': 'select * from business where true', 'hits': 0}, timeout=30)
        response.raise_for_status()
        root = response.json()['root']
        if root.get('coverage', {}).get('full') and root['fields']['totalCount'] == expected:
            return
        time.sleep(2)
    raise TimeoutError(f'Expected {expected} searchable businesses')


def feed(args):
    index = setup.index_path(args.index_dir)
    container = setup.managed_container(args.name)
    labels = container['Config']['Labels']
    if not container['State']['Running'] or labels['competition2.index'] != str(index):
        raise ValueError('The selected container must be running with the selected index')
    endpoint = f'http://127.0.0.1:{labels["competition2.query_port"]}'
    metadata = json.loads((index / 'metadata.json').read_text())
    with (args.embeddings / 'manifest.json').open('rb') as source:
        embeddings_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    expected = {'database_sha256': database_hash(args.database), 'index_id': metadata['id'],
                'embeddings_sha256': embeddings_hash}
    embedding_manifest = json.loads((args.embeddings / 'manifest.json').read_text())
    if not embedding_manifest['complete'] or embedding_manifest['database_sha256'] != expected['database_sha256']:
        raise ValueError('Embedding cache and database do not match')
    checkpoint_path = index / 'business_feed.json'
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        if any(checkpoint[key] != value for key, value in expected.items()):
            raise ValueError('Business feed checkpoint does not match the index or inputs')
    else:
        checkpoint = {**expected, 'last_business_id': -1, 'count': 0, 'complete': False}
        save_manifest(checkpoint_path, checkpoint)
    categories = np.load(args.embeddings / 'categories.npy', mmap_mode='r')
    with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        count = db.execute('SELECT count(*) FROM businesses').fetchone()[0]
        if checkpoint['complete']:
            if checkpoint['count'] != count:
                raise ValueError('Business feed count does not match database')
            wait_for_count(endpoint, count)
            print(f'Business feed is complete: {count:,} businesses')
            return
        cursor = db.execute('''SELECT business_id_num, name, categories, attributes FROM businesses
                               WHERE business_id_num > ? ORDER BY business_id_num''', (checkpoint['last_business_id'],))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while rows := cursor.fetchmany(args.batch_size):
                list(pool.map(lambda row: put_document(endpoint, document(row, categories)), rows))
                checkpoint['last_business_id'] = rows[-1][0]
                checkpoint['count'] += len(rows)
                save_manifest(checkpoint_path, checkpoint)
                print(f"Indexed {checkpoint['count']:,}/{count:,} businesses", flush=True)
    if checkpoint['count'] != count:
        raise ValueError('Feed did not process every business')
    wait_for_count(endpoint, count)
    checkpoint['complete'] = True
    save_manifest(checkpoint_path, checkpoint)
    print(f'Business feed complete: {count:,} businesses')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    if min(args.workers, args.batch_size) < 1:
        parser.error('workers and batch size must be positive')
    lock_dir = ROOT / 'tmp/vespa'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_dir / 'setup.lock', timeout=0):
        feed(args)


if __name__ == '__main__':
    main()
