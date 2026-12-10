#!/usr/bin/env python3
"""Collect holdout review pools and train EXP15's rating-correction model."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import lightgbm as lgb
import numpy as np

from experiments.exp15.features import FEATURE_NAMES, pool_features
from src.evaluation import read_rows


ROOT = Path(__file__).resolve().parents[2]


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def settings(args):
    files = {'database': args.database, 'targets': args.targets, 'labels': args.labels,
             'clusters': args.clusters, 'distances': args.distances / 'metadata.json',
             'embeddings': args.embeddings / 'manifest.json', 'feed': args.index_dir / 'feed.json',
             'run_code': ROOT / 'experiments/exp15/run.py', 'search_code': ROOT / 'experiments/exp15/search.py',
             'prediction_code': ROOT / 'experiments/exp15/predict.py',
             'feature_code': ROOT / 'experiments/exp15/features.py',
             'ranking_profile': ROOT / 'vespa/application/schemas/ltr_review/exp15_review.profile',
             'baseline_code': ROOT / 'src/baseline_predictor.py'}
    return {'files': {name: {'path': str(path.resolve()), 'sha256': fingerprint(path)} for name, path in files.items()},
            'batch_size': args.batch_size, 'review_limit': args.review_limit, 'top_fraction': args.top_fraction,
            'shrinkage': args.shrinkage, 'exclude_target_pair': args.exclude_target_pair,
            'features': list(FEATURE_NAMES)}


def prepare(args):
    expected = settings(args)
    if args.resume:
        work = args.resume.resolve()
        if json.loads((work / 'settings.json').read_text()) != expected:
            raise ValueError('Resume inputs or feature settings do not match the training run')
        return work
    targets = read_rows(args.targets)
    labels = read_rows(args.labels)
    pairs = [(row['user_id'], row['business_id']) for row in targets]
    truth = {(row['user_id'], row['business_id']): row for row in labels}
    if len(set(pairs)) != len(pairs) or len(truth) != len(labels) or set(pairs) != truth.keys():
        raise ValueError('Training targets and labels must contain the same unique pairs')
    name = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    work = args.data / name
    inputs = work / 'inputs'
    inputs.mkdir(parents=True)
    label_dir = work / 'labels'
    label_dir.mkdir(parents=True)
    for start in range(0, len(targets), args.batch_size):
        name = f'batch-{start // args.batch_size:04}.jsonl'
        with (inputs / name).open('w') as stream, (label_dir / name).open('w') as label_stream:
            for row in targets[start:start + args.batch_size]:
                stream.write(json.dumps(row) + '\n')
                label_stream.write(json.dumps(truth[(row['user_id'], row['business_id'])]) + '\n')
    (work / 'settings.json').write_text(json.dumps(expected, indent=2) + '\n')
    return work


def collect_batch(args, work, targets):
    batch = work / 'batches' / targets.stem
    batch.mkdir(parents=True, exist_ok=True)
    complete = sorted(batch.glob('run-*/results.json'))
    if not complete:
        command = [sys.executable, '-m', 'experiments.exp15.run', '--database', str(args.database),
                   '--targets', str(targets), '--labels', str(work / 'labels' / targets.name), '--clusters', str(args.clusters),
                   '--distances', str(args.distances), '--embeddings', str(args.embeddings),
                   '--index-dir', str(args.index_dir), '--name', args.name,
                   '--sample-size', str(len(read_rows(targets))), '--review-limit', str(args.review_limit),
                   '--top-fraction', str(args.top_fraction), '--shrinkage', str(args.shrinkage),
                   '--workers', str(args.workers), '--output', str(batch)]
        if args.exclude_target_pair:
            command.append('--exclude-target-pair')
        log_dir = args.logs / work.name
        log_dir.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with (log_dir / f'{targets.stem}.log').open('a') as stream:
                    subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                print(f'Retrying {targets.stem}', flush=True)
        complete = sorted(batch.glob('run-*/results.json'))
    return complete[-1].parent / 'pools.jsonl'


def collect(args, work):
    batches = sorted((work / 'inputs').glob('batch-*.jsonl'))
    paths = []
    with ThreadPoolExecutor(max_workers=args.parallel_batches) as executor:
        jobs = [executor.submit(collect_batch, args, work, batch) for batch in batches]
        try:
            for job in as_completed(jobs):
                paths.append(job.result())
                print(f'Completed {len(paths)}/{len(batches)} batches', flush=True)
        except Exception:
            for job in jobs:
                job.cancel()
            raise
    return sorted(paths, key=lambda path: path.parents[1].name)


def fit(paths, args, work):
    features, residuals, baselines, ratings, pairs = [], [], [], [], set()
    for path in paths:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                pair = (row['user_id'], row['business_id'])
                if pair in pairs:
                    raise ValueError('Duplicate training pair')
                pairs.add(pair)
                features.append(pool_features(row))
                baselines.append(row['baseline'])
                ratings.append(row['actual_stars'])
                residuals.append(row['actual_stars'] - row['baseline'])
    expected = {(row['user_id'], row['business_id']) for row in read_rows(args.targets)}
    if pairs != expected:
        raise ValueError('Collected training pairs do not match the holdout')
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(residuals, dtype=np.float32)
    baseline = np.asarray(baselines, dtype=np.float64)
    truth = np.asarray(ratings, dtype=np.float64)
    order = np.random.default_rng(args.seed).permutation(len(y))
    count = round(len(y) * .2)
    train_indices, internal_indices = order[count:], order[:count]
    params = {'objective': 'regression', 'learning_rate': .05, 'num_leaves': args.num_leaves,
              'min_child_samples': args.min_child_samples, 'n_estimators': 500, 'n_jobs': args.threads,
              'random_state': args.seed, 'verbosity': -1}
    model = lgb.LGBMRegressor(**params)
    model.fit(x[train_indices], y[train_indices], feature_name=list(FEATURE_NAMES),
              eval_set=[(x[internal_indices], y[internal_indices])],
              callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
    epochs = model.best_iteration_
    internal_predictions = baseline[internal_indices] + model.booster_.predict(x[internal_indices], num_threads=args.threads)
    internal_rmse = float(np.sqrt(np.mean((internal_predictions - truth[internal_indices]) ** 2)))
    params['n_estimators'] = epochs
    final = lgb.LGBMRegressor(**params)
    final.fit(x, y, feature_name=list(FEATURE_NAMES))
    output = args.output / work.name
    output.mkdir(parents=True)
    final.booster_.save_model(str(output / 'model.txt'))
    metadata = {'work_directory': str(work), 'features': list(FEATURE_NAMES), 'training_pairs': len(y),
                'target': 'training rating minus EXP0 prediction', 'internal_fraction': .2,
                'internal_rmse': internal_rmse, 'best_trees': epochs, 'parameters': params,
                'model': str((output / 'model.txt').resolve())}
    (output / 'training.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--targets', type=Path, default=ROOT / 'tmp/data/train_split/holdout_targets.jsonl')
    parser.add_argument('--labels', type=Path, default=ROOT / 'tmp/data/train_split/holdout_ratings.jsonl')
    parser.add_argument('--clusters', type=Path)
    parser.add_argument('--distances', type=Path)
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/data/exp15/training')
    parser.add_argument('--logs', type=Path, default=ROOT / 'tmp/evaluation/exp15/training')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp15')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--batch-size', type=int, default=200)
    parser.add_argument('--parallel-batches', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--review-limit', type=int, default=10)
    parser.add_argument('--top-fraction', type=float, default=.1)
    parser.add_argument('--shrinkage', type=float, default=5)
    parser.add_argument('--exclude-target-pair', action='store_true')
    parser.add_argument('--num-leaves', type=int, default=31)
    parser.add_argument('--min-child-samples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not all(path.resolve().is_relative_to((ROOT / 'tmp/data').resolve()) for path in (args.targets, args.labels)):
        parser.error('training targets and labels must be training-derived files under tmp/data')
    if min(args.batch_size, args.parallel_batches, args.workers, args.threads, args.review_limit,
           args.num_leaves, args.min_child_samples) < 1:
        parser.error('batch size, worker counts, and review limit must be positive')
    if not 0 < args.top_fraction <= 1 or args.shrinkage < 0:
        parser.error('top fraction must be in (0, 1] and shrinkage must be nonnegative')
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
    work = prepare(args)
    print(f'Training inputs: {work}', flush=True)
    paths = collect(args, work)
    fit(paths, args, work)


if __name__ == '__main__':
    main()
