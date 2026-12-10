#!/usr/bin/env python3
"""Inspect reviews similar to a user's reviews in the target business cluster."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from uuid import uuid4

import numpy as np
from experiments.exp15.search import build_pool
from experiments.exp15.predict import predict_rating
from experiments.exp15.features import FEATURE_NAMES, pool_features
from src.baseline_predictor import predict as baseline_predict, training_means
from src.evaluation import evaluate, read_rows
from vespa import setup


ROOT = Path(__file__).resolve().parents[2]


def pick_reviews(reviews, limit):
    """Choose recent reviews in round-robin order across the rating range."""
    if len(reviews) <= limit:
        return reviews
    by_rating = {rating: [review for review in reviews if review['stars'] == rating]
                 for rating in (1, 5, 2, 4, 3)}
    selected = []
    while len(selected) < limit:
        for rating in (1, 5, 2, 4, 3):
            if by_rating[rating]:
                selected.append(by_rating[rating].pop(0))
                if len(selected) == limit:
                    break
    return selected


def sample_targets(targets, users, businesses, assignments, counts, size, seed):
    groups = {name: [] for name in ('0', '1–3', '4–10', '11+')}
    for target in targets:
        user = users.get(target['user_id'], -1)
        business = businesses.get(target['business_id'])
        cluster = int(assignments[business]) if business is not None else -1
        count = counts.get((user, cluster), 0) if cluster >= 0 else 0
        group = '0' if count == 0 else '1–3' if count <= 3 else '4–10' if count <= 10 else '11+'
        groups[group].append({**target, 'user_num': user, 'business_num': business,
                              'cluster': cluster, 'history_count': count, 'history_group': group})
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < size and any(groups.values()):
        for group in groups.values():
            if group and len(selected) < size:
                selected.append(group.pop())
    return selected


def find_pool(target, reviews, distances, has_categories, vectors, executor, endpoint, args):
    business = target['business_num']
    if business is None:
        return [], None, [], 'Target business is not in the database.'
    attempts = []

    def attempt(cluster, rank):
        sources = reviews[(target['user_num'], cluster)]
        if getattr(args, 'exclude_target_pair', False):
            sources = [review for review in sources if review['business_id_num'] != business]
        if cluster is not None:
            sources = pick_reviews(sources, args.review_limit)
        if sources and getattr(args, 'exclude_target_pair', False):
            found = build_pool(endpoint, business, sources, vectors, executor, args.top_fraction, target['user_num'])
        else:
            found = build_pool(endpoint, business, sources, vectors, executor, args.top_fraction) if sources else []
        attempts.append({'cluster': cluster if cluster is not None else 'all', 'rank': rank,
                         'sources': sources, 'source_count': len(sources), 'pool_size': len(found)})
        print(f"{target['business_id']}: cluster {cluster if cluster is not None else 'all'}, "
              f"rank {rank}, {len(found)} matches", flush=True)
        return sources, found

    if has_categories[business]:
        order = np.argsort(distances[business], kind='stable')
        if order[0] != target['cluster']:
            raise ValueError('Target cluster and distance ordering do not agree')
        for rank, cluster in enumerate(order[:3]):
            sources, found = attempt(int(cluster), rank)
            if sources:
                reason = None if found else 'No eligible target reviews in the selected rating groups.'
                return attempts, int(cluster), found, reason
    sources, found = attempt(None, None)
    if found:
        return attempts, 'all', found, None
    reason = 'No eligible target reviews in the selected rating groups.' if sources else 'User has no training reviews.'
    return attempts, 'all' if sources else None, [], reason


def target_baseline(target, reviews, baseline, exclude_pair):
    if exclude_pair:
        history = reviews[(target['user_num'], None)]
        remaining = [row['stars'] for row in history if row['business_id_num'] != target['business_num']]
        user_means = {target['user_id']: sum(remaining) / len(remaining)} if remaining else {}
        return baseline_predict([target], user_means, *baseline[1:])[0]['stars']
    return baseline_predict([target], *baseline)[0]['stars']


def excerpt(text, length=300):
    text = ' '.join(text.split())
    return text if len(text) <= length else text[:length].rstrip() + '…'


def write_report(path, cases):
    lines = ['# EXP15 sample', '']
    for case in cases:
        actual = f" · actual: {case['actual_stars']:.0f}★" if 'actual_stars' in case else ''
        lines.extend([f"## {case['business_name']} · target cluster {case['cluster']}", '',
                      f"User: `{case['user_id']}` · selected cluster: {case['selected_cluster']} · "
                      f"pool: {len(case['pool'])} reviews", '',
                      f"Prediction: **{case['stars']:.3f}** · EXP0: {case['baseline']:.3f} · "
                      f"pool weight: {case['confidence']:.3f}{actual}", ''])
        counts = ', '.join(f"{rating}★: {count}" for rating, count in case['rating_counts'].items() if count)
        if counts:
            lines.extend([f'Pool ratings: {counts}', ''])
        for attempt in case['attempts']:
            scope = ('All user reviews' if attempt['cluster'] == 'all' else
                     f"Cluster {attempt['cluster']} (distance rank {attempt['rank']})")
            lines.append(f"- {scope}: "
                         f"{attempt['source_count']} source reviews, {attempt['pool_size']} matches.")
        if case['reason']:
            lines.extend(['', case['reason']])
        if case['pool']:
            selected = next(attempt for attempt in case['attempts'] if attempt['cluster'] == case['selected_cluster'])
            lines.extend(['', '### Source reviews', ''])
            for source in selected['sources']:
                lines.append(f"- **{source['stars']}★** · {source['business_name']}: {excerpt(source['text'], 220)}")
            lines.extend(['', '### Matching target reviews', ''])
        for hit in case['pool']:
            lines.append(f"- **{hit['stars']}★** · {len(hit['paths'])} paths · {excerpt(hit['text'], 220)}")
            for match in hit['paths'][:3]:
                score = (f"{match['first_score']:.3f}" if match['second_score'] is None else
                         f"{match['first_score']:.3f} → {match['second_score']:.3f}")
                lines.append(f"  - {score} · source {match['source_stars']}★ → first match {match['first_stars']}★")
            if len(hit['paths']) > 3:
                lines.append(f"  - …and {len(hit['paths']) - 3} more paths in pools.jsonl.")
        lines.append('')
    path.write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--targets', type=Path, default=ROOT / 'tmp/data/train_split/holdout_targets.jsonl')
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--clusters', type=Path)
    parser.add_argument('--distances', type=Path)
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--sample-size', type=int, default=8)
    parser.add_argument('--review-limit', type=int, default=10)
    parser.add_argument('--top-fraction', type=float, default=0.1)
    parser.add_argument('--shrinkage', type=float, default=5.0)
    parser.add_argument('--model', type=Path, help='trained LightGBM correction model')
    parser.add_argument('--exclude-target-pair', action='store_true',
                        help='exclude the target pair from training examples')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/evaluation/exp15')
    args = parser.parse_args()
    if min(args.sample_size, args.review_limit, args.workers) < 1:
        parser.error('sample size, review limit, and workers must be positive')
    if args.shrinkage < 0:
        parser.error('shrinkage must be nonnegative')
    if not 0 < args.top_fraction <= 1:
        parser.error('top fraction must be between 0 and 1')
    model = None
    if args.model:
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(args.model))
        if model.feature_name() != list(FEATURE_NAMES):
            raise ValueError('Model features do not match EXP15')
    if args.clusters is None:
        options = sorted((ROOT / 'tmp/artifacts/exp14').glob('run-*/clusters.npz'))
        if not options:
            parser.error('EXP14 business clusters are required')
        args.clusters = options[-1]
    if args.distances is None:
        options = sorted((ROOT / 'tmp/data/exp14/category_distances').glob('run-*/metadata.json'))
        if not options:
            parser.error('EXP14 category distances are required')
        args.distances = options[-1].parent
    cluster_info = json.loads((args.clusters.parent / 'results.json').read_text())
    embeddings_info = json.loads((args.embeddings / 'manifest.json').read_text())
    feed = json.loads((args.index_dir / 'feed.json').read_text())
    distance_info = json.loads((args.distances / 'metadata.json').read_text())
    with args.database.open('rb') as stream:
        fingerprint = hashlib.file_digest(stream, 'sha256').hexdigest()
    with (args.embeddings / 'manifest.json').open('rb') as stream:
        embeddings_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    with args.clusters.open('rb') as stream:
        cluster_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (not embeddings_info['complete'] or not feed['complete'] or
            any(value != fingerprint for value in (cluster_info['database_sha256'],
                                                     embeddings_info['database_sha256'], feed['database_sha256'],
                                                     distance_info['database_sha256'])) or
            feed['embeddings_sha256'] != embeddings_hash or distance_info['clusters_sha256'] != cluster_hash):
        raise ValueError('Clusters, embeddings, index, and database do not match')
    container = setup.managed_container(args.name)
    labels = container['Config']['Labels']
    if not container['State']['Running'] or labels['competition2.index'] != str(args.index_dir.resolve()):
        raise ValueError('The selected Vespa container must be running with this index')
    endpoint = f"http://127.0.0.1:{labels['competition2.query_port']}"
    vectors = np.load(args.embeddings / 'reviews.npy', mmap_mode='r')
    with np.load(args.clusters) as cluster_data:
        assignments = cluster_data['assignments']
    distances = np.load(args.distances / 'distances.npy', mmap_mode='r')
    has_categories = np.load(args.distances / 'has_categories.npy', mmap_mode='r')

    targets = read_rows(args.targets)
    with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
        places = {row['business_id_num']: dict(row) for row in
                  db.execute('SELECT business_id_num, business_id, name FROM businesses')}
        businesses = {row['business_id']: number for number, row in places.items()}
        wanted = {users[row['user_id']] for row in targets if row['user_id'] in users}
        counts = Counter()
        for user, business in db.execute('SELECT user_id_num, business_id_num FROM train_review'):
            cluster = int(assignments[business])
            if user in wanted and cluster >= 0:
                counts[(user, cluster)] += 1
        sample = sample_targets(targets, users, businesses, assignments, counts, args.sample_size, args.seed)
        selected_users = {row['user_num'] for row in sample if row['user_num'] >= 0}
        reviews = defaultdict(list)
        if selected_users:
            placeholders = ','.join('?' for _ in selected_users)
            query = f'''SELECT review_id_num, user_id_num, business_id_num, stars, text, date
                        FROM train_review WHERE user_id_num IN ({placeholders}) ORDER BY review_id_num DESC'''
            for row in db.execute(query, list(selected_users)):
                review = dict(row)
                review['business_name'] = places[review['business_id_num']]['name']
                cluster = int(assignments[review['business_id_num']])
                reviews[(review['user_id_num'], None)].append(review)
                if cluster >= 0:
                    reviews[(review['user_id_num'], cluster)].append(review)

    name = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / name
    output.mkdir(parents=True)
    baseline = training_means(args.database)
    cases = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for target in sample:
            pair_reviews = ([row for row in reviews[(target['user_num'], None)]
                             if row['business_id_num'] == target['business_num']]
                            if args.exclude_target_pair else [])
            if pair_reviews and target['cluster'] >= 0:
                target['history_count'] -= len(pair_reviews)
            attempts, selected_cluster, found, reason = find_pool(
                target, reviews, distances, has_categories, vectors, pool, endpoint, args)
            baseline_rating = target_baseline(target, reviews, baseline, bool(pair_reviews))
            prediction = predict_rating(found, baseline_rating, args.shrinkage)
            case = {**target, 'business_name': places[target['business_num']]['name'] if target['business_num'] is not None else '',
                    'selected_cluster': selected_cluster, 'attempts': attempts, 'pool': found, 'reason': reason,
                    **prediction}
            if model is not None:
                case['heuristic_stars'] = case['stars']
                case['model_correction'] = float(model.predict([pool_features(case)], num_threads=1)[0])
                case['stars'] = case['baseline'] + case['model_correction']
            cases.append(case)
            print(f"Sample {len(cases)}/{len(sample)}: {len(found)} target reviews", flush=True)
    predictions = [{key: case[key] for key in ('user_id', 'business_id', 'stars')} for case in cases]
    summary = {'targets': str(args.targets), 'clusters': str(args.clusters), 'sample_size': len(cases),
               'history_groups': dict(Counter(case['history_group'] for case in cases)),
               'pairs_with_pool': sum(bool(case['pool']) for case in cases),
               'distinct_target_reviews': sum(len(case['pool']) for case in cases),
               'top_fraction': args.top_fraction, 'shrinkage': args.shrinkage, 'seed': args.seed,
               'model': str(args.model.resolve()) if args.model else None,
               'output': str(output.resolve())}
    if args.labels:
        pairs = {(case['user_id'], case['business_id']) for case in cases}
        labels = [row for row in read_rows(args.labels) if (row['user_id'], row['business_id']) in pairs]
        baseline_rows = [{'user_id': case['user_id'], 'business_id': case['business_id'],
                          'stars': case['baseline']} for case in cases]
        summary['metrics'] = evaluate(predictions, labels)
        summary['baseline_metrics'] = evaluate(baseline_rows, labels)
        truth = {(row['user_id'], row['business_id']): row['stars'] for row in labels}
        for case in cases:
            case['actual_stars'] = truth[(case['user_id'], case['business_id'])]
    with (output / 'pools.jsonl').open('w') as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + '\n')
    with (output / 'predictions.jsonl').open('w') as stream:
        for row in predictions:
            stream.write(json.dumps(row) + '\n')
    write_report(output / 'sample.md', cases)
    (output / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
