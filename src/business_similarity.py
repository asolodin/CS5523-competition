"""Build the training-only ratings and business similarity cache for EXP1."""

from collections import deque
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
from itertools import groupby
import math
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
WORKER_DB = None


class Pearson:
    def __init__(self):
        self.count = 0
        self.mean_x = self.mean_y = 0.0
        self.variance_x = self.variance_y = self.covariance = 0.0

    def step(self, x, y):
        self.count += 1
        dx, dy = x - self.mean_x, y - self.mean_y
        self.mean_x += dx / self.count
        self.mean_y += dy / self.count
        self.variance_x += dx * (x - self.mean_x)
        self.variance_y += dy * (y - self.mean_y)
        self.covariance += dx * (y - self.mean_y)

    def finalize(self):
        if self.count < 2 or self.variance_x <= 0 or self.variance_y <= 0:
            return None
        return max(-1.0, min(1.0, self.covariance / math.sqrt(self.variance_x * self.variance_y)))


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_ratings(source, cache):
    cache.execute('''CREATE TABLE ratings (
        user_id_num INTEGER NOT NULL, business_id_num INTEGER NOT NULL, rating REAL NOT NULL,
        PRIMARY KEY (user_id_num, business_id_num)) WITHOUT ROWID''')
    rows = source.execute('''SELECT user_id_num, business_id_num, stars FROM train_review
        ORDER BY user_id_num, business_id_num, julianday(date) DESC, review_id_num DESC''')
    groups = groupby(rows, key=lambda row: (row[0], row[1]))
    cache.executemany('INSERT INTO ratings VALUES (?, ?, ?)',
                      ((user, business, next(group)[2]) for (user, business), group in groups))
    cache.execute('CREATE INDEX ratings_business ON ratings(business_id_num, user_id_num, rating)')
    cache.execute('''CREATE TABLE similarity (
        b1 INTEGER NOT NULL, b2 INTEGER NOT NULL, correlation REAL NOT NULL, co_rater_count INTEGER NOT NULL,
        PRIMARY KEY (b1, b2)) WITHOUT ROWID''')
    cache.commit()


def initialize_worker(path):
    global WORKER_DB
    WORKER_DB = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    WORKER_DB.create_aggregate('pearson', 2, Pearson)


def calculate_batch(businesses):
    pairs = []
    for business in businesses:
        rows = WORKER_DB.execute('''SELECT other.business_id_num,
            pearson(current.rating, other.rating), COUNT(*)
            FROM ratings current JOIN ratings other ON current.user_id_num=other.user_id_num
            WHERE current.business_id_num=? AND other.business_id_num>?
            GROUP BY other.business_id_num ORDER BY other.business_id_num''', (business, business))
        pairs.extend((business, other, correlation, count) for other, correlation, count in rows
                     if correlation is not None)
    return len(businesses), pairs


def build_pairs(cache, path, workers):
    businesses = [row[0] for row in cache.execute('SELECT DISTINCT business_id_num FROM ratings ORDER BY business_id_num')]
    batches = iter(businesses[i:i + 32] for i in range(0, len(businesses), 32))
    context = multiprocessing.get_context('spawn')
    processed = count = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=initialize_worker, initargs=(path,)) as pool:
        pending = deque()
        for _ in range(workers * 2):
            batch = next(batches, None)
            if batch is not None:
                pending.append(pool.submit(calculate_batch, batch))
        while pending:
            batch_count, rows = pending.popleft().result()
            cache.executemany('INSERT INTO similarity VALUES (?, ?, ?, ?)', rows)
            cache.commit()
            processed += batch_count
            count += len(rows)
            batch = next(batches, None)
            if batch is not None:
                pending.append(pool.submit(calculate_batch, batch))
            if processed % 1024 == 0 or processed == len(businesses):
                print(f'Built similarities for {processed:,}/{len(businesses):,} businesses', file=sys.stderr, flush=True)
    return count


def prepare_cache(database, workers=12):
    """Return a reusable cache built exclusively from this database's reviews."""
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as source:
        if source.execute('PRAGMA journal_mode').fetchone()[0].lower() == 'wal':
            raise ValueError('build similarities from a non-WAL database snapshot')
    digest = fingerprint(database)
    directory = ROOT / 'tmp/sqlite'
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f'exp1-{digest}.sqlite3'
    if destination.exists():
        return destination
    fd, temporary_name = tempfile.mkstemp(prefix='.exp1-', suffix='.sqlite3', dir=directory)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as source, \
             closing(sqlite3.connect(temporary)) as cache:
            cache.execute('PRAGMA journal_mode=WAL')
            prepare_ratings(source, cache)
            print('Prepared latest training ratings', file=sys.stderr, flush=True)
            count = build_pairs(cache, temporary, workers)
            cache.execute('CREATE TABLE metadata (source_sha256 TEXT NOT NULL)')
            cache.execute('INSERT INTO metadata VALUES (?)', (digest,))
            cache.commit()
            cache.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            cache.execute('PRAGMA journal_mode=DELETE')
            print(f'Built {count:,} business similarities', file=sys.stderr, flush=True)
        if fingerprint(database) != digest:
            raise ValueError('training database changed while building similarities')
        try:
            os.link(temporary, destination)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    print(prepare_cache(args.database, args.workers))
