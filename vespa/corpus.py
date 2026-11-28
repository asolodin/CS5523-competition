"""Training-only statistics and query features for the review index."""

from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np

from vespa.prepare_embeddings import WIDTH, database_hash, normalized


class Corpus:
    def __init__(self, database, embeddings):
        database = Path(database).resolve()
        embeddings = Path(embeddings).resolve()
        metadata = json.loads((embeddings / 'manifest.json').read_text())
        if not metadata['complete'] or metadata['database_sha256'] != database_hash(database):
            raise ValueError('Embeddings must be complete and match the training database')
        self.reviews = np.load(embeddings / 'reviews.npy', mmap_mode='r')
        self.categories = np.load(embeddings / 'categories.npy', mmap_mode='r')
        self.user_sums = np.load(embeddings / 'user_sums.npy', mmap_mode='r')
        self.connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
        self.connection.row_factory = sqlite3.Row
        self.users = {row['user_id']: row['user_id_num'] for row in self.connection.execute(
            'SELECT user_id, user_id_num FROM users')}
        self.user_ids = {number: user for user, number in self.users.items()}
        self.businesses = {}
        self.business_ids = {}
        self.by_name = defaultdict(list)
        for row in self.connection.execute('SELECT * FROM businesses'):
            business = dict(row)
            number = business['business_id_num']
            self.businesses[number] = business
            self.business_ids[business['business_id']] = number
            self.by_name[(business['name'] or '').strip().casefold()].append(number)
        self.user_hist = np.zeros((metadata['user_count'], 5), dtype=np.int64)
        self.business_hist = np.zeros((metadata['business_count'], 5), dtype=np.int64)
        self.pairs = defaultdict(list)
        for row in self.connection.execute('SELECT review_id_num, user_id_num, business_id_num, stars FROM train_review'):
            number, user, business, stars = row
            self.user_hist[user, stars - 1] += 1
            self.business_hist[business, stars - 1] += 1
            self.pairs[(user, business)].append((number, stars))

    def close(self):
        self.connection.close()

    def query(self, user_id, business_id):
        user = self.users.get(user_id, -1)
        business = self.business_ids.get(business_id, -1)
        user_hist = self.user_hist[user].copy() if user >= 0 else np.zeros(5, dtype=np.int64)
        business_hist = self.business_hist[business].copy() if business >= 0 else np.zeros(5, dtype=np.int64)
        user_vector = np.array(self.user_sums[user], dtype=np.float32) if user >= 0 else np.zeros(WIDTH, dtype=np.float32)
        for number, stars in self.pairs.get((user, business), ()):
            user_hist[stars - 1] -= 1
            business_hist[stars - 1] -= 1
            user_vector -= self.reviews[number]
        user_count = int(user_hist.sum())
        business_count = int(business_hist.sum())
        user_vector = normalized(user_vector) if user_count else np.zeros(WIDTH, dtype=np.float32)
        stars = np.arange(1, 6)
        target = self.businesses.get(business)
        name = (target['name'] or '').strip() if target else ''
        category_text = (target['categories'] or '').strip() if target else ''
        attributes = np.frombuffer(target['attributes'], dtype=np.int8).astype(np.float32) if target else np.full(81, -128, dtype=np.float32)
        known = (attributes != -128).astype(np.float32)
        category = np.asarray(self.categories[business], dtype=np.float32) if business >= 0 else np.zeros(WIDTH, dtype=np.float32)
        exact = self.by_name.get(name.casefold(), []) if name else []
        return {
            'user': user, 'business': business, 'name': name, 'categories': category_text,
            'target_user_count': user_count, 'target_user_mean': float(user_hist @ stars / user_count) if user_count else 0,
            'target_business_count': business_count,
            'target_business_mean': float(business_hist @ stars / business_count) if business_count else 0,
            'user_hist': user_hist.astype(float).tolist(), 'business_hist': business_hist.astype(float).tolist(),
            'user_embedding': user_vector.tolist(), 'category_embedding': category.tolist(),
            'attribute_values': attributes.tolist(), 'attribute_known': known.tolist(),
            'exact_name_businesses': {str(number): 1.0 for number in exact},
        }
