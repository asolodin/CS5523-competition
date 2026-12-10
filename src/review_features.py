#!/usr/bin/env python3
"""Build reusable EXP3 feature vectors from the training database."""

import argparse
from contextlib import closing
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from src.build_yelp_db import FEATURES

ROOT = Path(__file__).resolve().parents[1]

HISTORY_FEATURES = ('count', 'mean', 'std', 'fraction_1', 'fraction_2', 'fraction_3',
                    'fraction_4', 'fraction_5', 'recent_count', 'recent_mean',
                    'recent_negative_fraction', 'recent_minus_mean')


class History:
    def __init__(self):
        self.ratings = []
        self.counts = [0] * 5
        self.by_counterpart = {}

    def update(self, counterpart, rating):
        self.ratings.append((counterpart, rating))
        self.counts[rating - 1] += 1
        counts = self.by_counterpart.setdefault(counterpart, [0] * 5)
        counts[rating - 1] += 1

    def features(self, exclude, window=10):
        excluded = self.by_counterpart.get(exclude, [0] * 5)
        counts = [total - removed for total, removed in zip(self.counts, excluded)]
        count = sum(counts)
        mean = sum((i + 1) * n for i, n in enumerate(counts)) / count if count else 0.0
        std = math.sqrt(sum(n * (i + 1 - mean) ** 2 for i, n in enumerate(counts)) / count) if count else 0.0
        fractions = [n / count for n in counts] if count else [0.0] * 5
        recent = []
        for counterpart, rating in reversed(self.ratings):
            if counterpart != exclude:
                recent.append(rating)
                if len(recent) == window:
                    break
        recent_mean = sum(recent) / len(recent) if recent else 0.0
        negative = sum(rating <= 2 for rating in recent) / len(recent) if recent else 0.0
        return (count, mean, std, *fractions, len(recent), recent_mean, negative,
                recent_mean - mean if recent else 0.0)


def static_vectors(db):
    user_rows = list(db.execute('SELECT user_id_num, features FROM users ORDER BY user_id_num'))
    business_rows = list(db.execute('SELECT business_id_num, attributes, categories FROM businesses ORDER BY business_id_num'))
    dimensions = [name for name, in db.execute('SELECT name FROM attribute_dimensions ORDER BY position')]
    codes = [set() for _ in dimensions]
    categories = set()
    for _, blob, raw in business_rows:
        for values, code in zip(codes, np.frombuffer(blob, dtype=np.int8)):
            values.add(int(code))
        if raw:
            categories.update(value.strip() for value in raw.split(',') if value.strip())
    attribute_columns = [(name, code) for name, values in zip(dimensions, codes) for code in sorted(values)]
    category_columns = sorted(categories)
    attrs = {key: index for index, key in enumerate(attribute_columns)}
    cats = {name: len(attrs) + index for index, name in enumerate(category_columns)}
    users = np.zeros((max(row[0] for row in user_rows) + 1, len(FEATURES)), dtype=np.float32)
    businesses = np.zeros((max(row[0] for row in business_rows) + 1, len(attrs) + len(cats)), dtype=np.uint8)
    for number, blob in user_rows:
        users[number] = (np.frombuffer(blob, dtype='<u2').astype('<u4') << 16).view('<f4')
    for number, blob, raw in business_rows:
        for name, code in zip(dimensions, np.frombuffer(blob, dtype=np.int8)):
            businesses[number, attrs[(name, int(code))]] = 1
        if raw:
            for category in raw.split(','):
                category = category.strip()
                if category:
                    businesses[number, cats[category]] = 1
    return users, businesses, attribute_columns, category_columns


def business_star_vectors(db, count):
    vectors = np.zeros((count, 2), dtype=np.float32)
    for number, stars in db.execute('SELECT business_id_num, stars FROM businesses'):
        if stars is None:
            vectors[number, 1] = 1.0
        else:
            vectors[number, 0] = stars
    return vectors


def prepare(database, output, full_history=False):
    output.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        users, businesses, attrs, categories = static_vectors(db)
        np.save(output / 'user_vectors.npy', users)
        np.save(output / 'business_vectors.npy', businesses)
        np.save(output / 'business_stars.npy', business_star_vectors(db, len(businesses)))
        count = db.execute('SELECT count(*) FROM train_review').fetchone()[0]
        arrays = {}
        for name, shape, dtype in (('user_ids', (count,), np.int32), ('business_ids', (count,), np.int32),
                                   ('review_ids', (count,), np.int64), ('labels', (count,), np.int8),
                                   ('user_history', (count, 12), np.float32), ('business_history', (count, 12), np.float32)):
            arrays[name] = np.lib.format.open_memmap(output / f'{name}.npy', mode='w+', dtype=dtype, shape=shape)
        user_history, business_history = {}, {}
        if full_history:
            all_reviews = db.execute('''SELECT user_id_num, business_id_num, stars
                                        FROM train_review ORDER BY julianday(date), review_id_num''')
            for user, business, rating in all_reviews:
                if user not in user_history:
                    user_history[user] = History()
                if business not in business_history:
                    business_history[business] = History()
                user_history[user].update(business, rating)
                business_history[business].update(user, rating)
        rows = db.execute('SELECT review_id_num, user_id_num, business_id_num, stars, julianday(date) FROM train_review ORDER BY julianday(date), review_id_num')
        written = 0
        for timestamp, group in groupby(rows, key=lambda row: row[4]):
            if timestamp is None:
                raise ValueError('training review has an invalid date')
            pending = []
            for review, user, business, rating, _ in group:
                pair = (user, business)
                uh = user_history.setdefault(user, History())
                bh = business_history.setdefault(business, History())
                arrays['user_ids'][written], arrays['business_ids'][written] = pair
                arrays['review_ids'][written], arrays['labels'][written] = review, rating
                arrays['user_history'][written] = uh.features(business)
                arrays['business_history'][written] = bh.features(user)
                written += 1
                pending.append((user, business, rating))
            if not full_history:
                for user, business, rating in pending:
                    user_history[user].update(business, rating)
                    business_history[business].update(user, rating)
            if written and written % 100000 < len(pending):
                print(f'Prepared {written:,} reviews', flush=True)
        for array in arrays.values():
            array.flush()
        del arrays
        with database.open('rb') as source:
            database_hash = hashlib.file_digest(source, 'sha256').hexdigest()
        resolved_database = database.resolve()
        database_name = (str(resolved_database.relative_to(ROOT)) if resolved_database.is_relative_to(ROOT)
                         else str(resolved_database))
        metadata = {'database': database_name, 'database_sha256': database_hash,
                    'training_rows': written,
                    'user_features': list(FEATURES), 'history_features': list(HISTORY_FEATURES),
                    'attribute_columns': attrs, 'category_columns': categories,
                    'user_vector_shape': users.shape, 'business_vector_shape': businesses.shape,
                    'history_window': 10}
        if full_history:
            metadata['history_scope'] = 'full_training_excluding_target_pair'
        (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    metadata = prepare(args.database, args.output)
    print(f"Prepared {metadata['training_rows']:,} reviews in {args.output}")


if __name__ == '__main__':
    main()
