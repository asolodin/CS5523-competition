#!/usr/bin/env python3
"""Predict ratings from similar businesses in the Vespa business index."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import unicodedata
from uuid import uuid4

import numpy as np
import requests

from src.evaluation import evaluate, read_rows
from src.baseline_predictor import predict as baseline_predict, training_means
from vespa import setup


ROOT = Path(__file__).resolve().parents[2]
LOCAL = threading.local()


def normalized_name(name):
    return ' '.join(unicodedata.normalize('NFKC', name or '').casefold().split())


def id_tensor(numbers):
    return {'cells': [{'address': {'business': str(number)}, 'value': 1.0} for number in numbers]}


class BusinessSearch:
    def __init__(self, database, embeddings, index_dir, name, targets):
        metadata = json.loads((index_dir / 'metadata.json').read_text())
        feed = json.loads((index_dir / 'business_feed.json').read_text())
        with database.open('rb') as source:
            database_hash = hashlib.file_digest(source, 'sha256').hexdigest()
        with (embeddings / 'manifest.json').open('rb') as source:
            embedding_hash = hashlib.file_digest(source, 'sha256').hexdigest()
        if (not feed['complete'] or feed['index_id'] != metadata['id'] or
                feed['database_sha256'] != database_hash or feed['embeddings_sha256'] != embedding_hash):
            raise ValueError('The index, database, and embeddings do not match')
        container = setup.managed_container(name)
        if not container['State']['Running'] or container['Config']['Labels']['competition2.index'] != str(index_dir.resolve()):
            raise ValueError('The selected Vespa container is not running with this index')
        self.endpoint = 'http://127.0.0.1:' + container['Config']['Labels']['competition2.query_port']
        self.baseline = training_means(database)
        self.categories = np.load(embeddings / 'categories.npy', mmap_mode='r')
        self.names = defaultdict(list)
        self.ratings = defaultdict(dict)
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            self.users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
            self.businesses = {row['business_id']: dict(row) for row in db.execute('SELECT * FROM businesses')}
            self.by_number = {row['business_id_num']: row for row in self.businesses.values()}
            for business in self.businesses.values():
                name = normalized_name(business['name'])
                if name:
                    self.names[name].append(business['business_id_num'])
            wanted = {self.users[row['user_id']] for row in targets if row['user_id'] in self.users}
            query = 'SELECT review_id_num, user_id_num, business_id_num, stars FROM train_review ORDER BY review_id_num DESC'
            for review, user, business, stars in db.execute(query):
                if user in wanted:
                    self.ratings[user].setdefault(business, []).append({'review_id_num': review, 'stars': stars})

    def query(self, user_id, business_id, limit, weights=None, min_score=0.75):
        ratings = self.ratings.get(self.users.get(user_id), {})
        if not ratings or business_id not in self.businesses:
            return self.fallback(user_id, business_id)
        business = self.businesses[business_id]
        number = business['business_id_num']
        name = business['name'] or ''
        categories = business['categories'] or ''
        terms = ['business_id_num in (' + ', '.join(map(str, ratings)) + ')']
        if name.strip():
            terms.append('business_name contains ({grammar:"any"}text(@anchor_name))')
        if categories.strip():
            terms.append('business_categories contains ({grammar:"any"}text(@anchor_categories))')
        attributes = np.frombuffer(business['attributes'], dtype=np.int8).astype(float)
        selection = 'rank(' + ', '.join(terms) + ')' if len(terms) > 1 else terms[0]
        query = f'select business_id_num from business where {selection} limit {limit}'
        body = {'yql': query, 'ranking.profile': 'exp5_hybrid', 'timeout': '120s',
                'anchor_name': name, 'anchor_categories': categories,
                'input.query(name_present)': int(bool(name.strip())),
                'input.query(category_present)': int(bool(categories.strip())),
                'input.query(category_vector)': {'values': self.categories[number].astype(float).tolist()},
                'input.query(attribute_values)': {'values': attributes.tolist()},
                'input.query(attribute_known)': {'values': (attributes != -128).astype(float).tolist()},
                'input.query(exact_names)': id_tensor(self.names.get(normalized_name(name), [])),
                'input.query(rated_businesses)': id_tensor(ratings)}
        if weights:
            for key, value in weights.items():
                body[f'input.query({key})'] = value
        if not hasattr(LOCAL, 'session'):
            LOCAL.session = requests.Session()
        response = LOCAL.session.post(self.endpoint + '/search/', json=body, timeout=(10, 150))
        response.raise_for_status()
        root = response.json()['root']
        if root.get('errors') or not root.get('coverage', {}).get('full'):
            raise ValueError(f'Vespa search failed or returned incomplete coverage: {root.get("errors")}')
        neighbors = []
        for hit in root.get('children', []):
            if hit['relevance'] < min_score:
                continue
            candidate = int(hit['fields']['business_id_num'])
            place = self.by_number[candidate]
            reviews = ratings.get(candidate, [])
            rating = reviews[0]['stars']
            neighbors.append({'business_id': place['business_id'], 'business_id_num': candidate,
                              'name': place['name'], 'score': hit['relevance'],
                              'reviews': reviews, 'prediction_rating': rating,
                              'prediction_rating_source': 'user_review'})
        total = sum(row['score'] for row in neighbors)
        if not total:
            return self.fallback(user_id, business_id)
        stars = sum(row['score'] * row['prediction_rating'] for row in neighbors) / total
        return {'user_id': user_id, 'business_id': business_id, 'stars': stars,
                'method': 'rated_businesses', 'neighbors': neighbors}

    def fallback(self, user_id, business_id):
        target = {'user_id': user_id, 'business_id': business_id}
        result = baseline_predict([target], *self.baseline)[0]
        return {**target, 'stars': result['stars'], 'method': 'exp0_fallback',
                'fallback_method': result['method'], 'neighbors': []}


def prepare_output(args, settings, targets):
    if args.resume:
        output = args.resume
        if json.loads((output / 'settings.json').read_text()) != settings:
            raise ValueError('Resume settings do not match the original run')
        details = output / 'prediction_details.jsonl'
        predictions = read_rows(details) if details.exists() else []
        expected = [(row['user_id'], row['business_id']) for row in targets[:len(predictions)]]
        if [(row['user_id'], row['business_id']) for row in predictions] != expected:
            raise ValueError('Saved predictions do not match the target order')
        return output, predictions
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    return output, []


def save_results(output, predictions, args, weights):
    with (output / 'predictions.jsonl').open('w') as scores:
        for row in predictions:
            scores.write(json.dumps({key: row[key] for key in ('user_id', 'business_id', 'stars')}) + '\n')
    results = {'experiment': 'exp5', 'targets': str(args.targets), 'limit': args.limit, 'min_score': args.min_score,
               'weights': weights, 'prediction_methods': dict(Counter(row['method'] for row in predictions)),
               'output': str(output.resolve())}
    if args.labels:
        labels = read_rows(args.labels)
        label_pairs = {(row['user_id'], row['business_id']) for row in labels}
        target_pairs = {(row['user_id'], row['business_id']) for row in predictions}
        if len(label_pairs) != len(labels) or len(target_pairs) != len(predictions) or label_pairs != target_pairs:
            raise ValueError('Targets and labels must contain the same unique pairs')
        available = [row for row in predictions if row['stars'] is not None]
        valid = {(row['user_id'], row['business_id']) for row in available}
        results['missing'] = len(predictions) - len(available)
        results['metrics'] = evaluate(available, [row for row in labels if (row['user_id'], row['business_id']) in valid]) if available else None
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--no-labels', dest='labels', action='store_const', const=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/scratch/exp5')
    parser.add_argument('--resume', type=Path, help='resume an incomplete output directory')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--min-score', type=float, default=0.75)
    parser.add_argument('--name-weight', type=float, default=0.7)
    parser.add_argument('--category-weight', type=float, default=0.2)
    parser.add_argument('--attribute-weight', type=float, default=0.1)
    parser.add_argument('--category-text-share', type=float, default=0.5)
    parser.add_argument('--exact-name-boost', type=float, default=0.5)
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 1:
        parser.error('workers and limit must be positive')
    allowed = (ROOT / 'tmp/scratch', ROOT / 'tmp/evaluation', ROOT / 'experiments/exp5/results')
    destination = args.resume or args.output
    if not any(destination.resolve().is_relative_to(path.resolve()) for path in allowed):
        parser.error('output must be inside tmp/scratch, tmp/evaluation, or experiments/exp5/results')
    targets = read_rows(args.targets)
    search = BusinessSearch(args.database, args.embeddings, args.index_dir, args.name, targets)
    weights = {'name_weight': args.name_weight, 'category_weight': args.category_weight,
               'attribute_weight': args.attribute_weight, 'category_text_share': args.category_text_share,
               'exact_name_boost': args.exact_name_boost}
    with args.targets.open('rb') as source:
        targets_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    with (args.index_dir / 'metadata.json').open('rb') as source:
        index_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    with (args.index_dir / 'business_feed.json').open('rb') as source:
        business_feed_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    settings = {'targets_sha256': targets_hash, 'index_metadata_sha256': index_hash,
                'business_feed_sha256': business_feed_hash,
                'database': str(args.database.resolve()), 'embeddings': str(args.embeddings.resolve()),
                'index': str(args.index_dir.resolve()), 'limit': args.limit, 'min_score': args.min_score, 'weights': weights,
                'labels': str(args.labels.resolve()) if args.labels else None}
    output, predictions = prepare_output(args, settings, targets)
    if (output / 'results.json').exists():
        print((output / 'results.json').read_text())
        return
    print(f'Output: {output.resolve()}', flush=True)
    print(f'Already predicted {len(predictions):,}/{len(targets):,} pairs', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with (output / 'prediction_details.jsonl').open('a') as details:
            for row in pool.map(lambda target: search.query(target['user_id'], target['business_id'], args.limit, weights, args.min_score), targets[len(predictions):]):
                predictions.append(row)
                details.write(json.dumps(row) + '\n')
                details.flush()
                if len(predictions) % 100 == 0 or len(predictions) == len(targets):
                    print(f'Predicted {len(predictions):,}/{len(targets):,} pairs', flush=True)
    save_results(output, predictions, args, weights)


if __name__ == '__main__':
    main()
