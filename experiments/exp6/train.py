#!/usr/bin/env python3
"""Collect training-review ranking groups and train the EXP6 LambdaMART model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
import lightgbm as lgb
import numpy as np

from vespa import setup
from vespa.corpus import Corpus
from vespa.prepare_embeddings import database_hash, save_manifest
from vespa.retrieval import FEATURES, RETRIEVAL_VERSION, feature_vector, retrieve


ROOT = Path(__file__).resolve().parents[2]


class FeatureRows(lgb.Sequence):
    """Let LightGBM read the feature file in batches."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return np.asarray(self.rows[index])


def collect_group(corpus, endpoint, pair):
    user, business = pair
    context = corpus.query(corpus.user_ids[user], corpus.businesses[business]['business_id'])
    hits = retrieve(endpoint, context)
    if not hits:
        return None
    features = np.asarray([feature_vector(hit) for hit in hits], dtype=np.float64)
    candidate_ratings = np.asarray([hit['fields']['stars'] for hit in hits], dtype=np.int8)
    groups = []
    for _, rating in corpus.pairs[pair]:
        relevance = 4 - np.abs(candidate_ratings - rating)
        groups.append((features, relevance))
    return groups


def collect(args, corpus, index, endpoint):
    output = args.data.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / 'manifest.json'
    feed = json.loads((index / 'feed.json').read_text())
    metadata = json.loads((index / 'metadata.json').read_text())
    with (args.embeddings / 'manifest.json').open('rb') as source:
        embeddings_sha256 = hashlib.file_digest(source, 'sha256').hexdigest()
    fingerprint = database_hash(args.database)
    if (not feed['complete'] or feed['index_id'] != metadata['id'] or
            feed['database_sha256'] != fingerprint or feed['embeddings_sha256'] != embeddings_sha256):
        raise ValueError('LTR training requires a completed index for this database and embedding cache')
    pairs = sorted(corpus.pairs)
    expected = {'database_sha256': fingerprint, 'index_id': metadata['id'],
                'application_sha256': setup.application_hash(include_exp5=False), 'embeddings_sha256': embeddings_sha256,
                'features': list(FEATURES), 'retrieval_version': RETRIEVAL_VERSION,
                'candidate_count': 50, 'pairs': len(pairs)}
    if checkpoint_path.exists():
        state = json.loads(checkpoint_path.read_text())
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError('LTR training data does not match the current index or feature configuration')
    else:
        if any(output.iterdir()):
            raise ValueError(f'LTR training data directory is not empty: {output}')
        state = {**expected, 'next_pair': 0, 'chunks': 0, 'groups': 0, 'candidates': 0, 'complete': False}
        save_manifest(checkpoint_path, state)
    if state['complete']:
        print(f'Using completed training features from {output}')
        return state
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while state['next_pair'] < len(pairs):
            start = state['next_pair']
            batch = pairs[start:start + args.batch_size]
            results = pool.map(lambda pair: collect_group(corpus, endpoint, pair), batch)
            groups = [group for result in results if result for group in result]
            if groups:
                features = np.concatenate([group[0] for group in groups])
                labels = np.concatenate([group[1] for group in groups])
                counts = np.asarray([len(group[1]) for group in groups], dtype=np.int32)
                chunk = output / f'chunk-{state["chunks"]:06d}.npz'
                temporary = chunk.with_suffix('.partial')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, features=features, labels=labels, groups=counts)
                temporary.replace(chunk)
                state['chunks'] += 1
                state['groups'] += len(groups)
                state['candidates'] += len(labels)
            state['next_pair'] += len(batch)
            save_manifest(checkpoint_path, state)
            print(f"Collected {state['next_pair']:,}/{len(pairs):,} pairs, {state['groups']:,} ranking groups", flush=True)
    state['complete'] = True
    save_manifest(checkpoint_path, state)
    return state


def train(args, state):
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output / f'run-{timestamp}-{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    features = np.lib.format.open_memmap(output / 'features.npy', mode='w+', dtype=np.float64,
                                         shape=(state['candidates'], len(FEATURES)))
    labels = np.lib.format.open_memmap(output / 'labels.npy', mode='w+', dtype=np.int8,
                                       shape=(state['candidates'],))
    groups = np.lib.format.open_memmap(output / 'groups.npy', mode='w+', dtype=np.int32,
                                       shape=(state['groups'],))
    row_offset = group_offset = 0
    for path in sorted(args.data.glob('chunk-*.npz')):
        with np.load(path) as chunk:
            rows, count = len(chunk['labels']), len(chunk['groups'])
            features[row_offset:row_offset + rows] = chunk['features']
            labels[row_offset:row_offset + rows] = chunk['labels']
            groups[group_offset:group_offset + count] = chunk['groups']
            row_offset += rows
            group_offset += count
    if row_offset != state['candidates'] or group_offset != state['groups']:
        raise ValueError('Training feature chunks are incomplete')
    features.flush()
    labels.flush()
    groups.flush()
    dataset = lgb.Dataset(FeatureRows(features), label=labels, group=groups, feature_name=list(FEATURES))
    parameters = {'objective': 'lambdarank', 'metric': 'ndcg', 'ndcg_eval_at': [1],
                  'label_gain': [0, 7, 12, 15, 16], 'learning_rate': 0.05, 'num_leaves': 31,
                  'num_threads': args.workers, 'verbosity': -1, 'seed': 42}
    print(f"Training on {state['groups']:,} groups and {state['candidates']:,} candidates", flush=True)

    def report_iteration(environment):
        count = environment.iteration + 1
        if count % 10 == 0 or count == args.trees:
            print(f'Trained {count}/{args.trees} trees', flush=True)

    model = lgb.train(parameters, dataset, num_boost_round=args.trees, callbacks=[report_iteration])
    model.save_model(str(output / 'model.txt'))
    (output / 'model.json').write_text(json.dumps(model.dump_model(), separators=(',', ':')) + '\n')
    training = {**state, 'trees': args.trees, 'objective': 'lambdarank',
                'relevance': '4 - abs(candidate_stars - target_stars)', 'label_gain': [0, 7, 12, 15, 16],
                'parameters': parameters}
    (output / 'training.json').write_text(json.dumps(training, indent=2) + '\n')
    print(f'Trained LTR model: {output / "model.json"}', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--data', type=Path, default=ROOT / 'tmp/artifacts/exp6/training_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/artifacts/exp6/models')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--trees', type=int, default=200)
    parser.add_argument('--deploy', action='store_true')
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.trees) < 1:
        parser.error('workers, batch size, and trees must be positive')
    index = setup.index_path(args.index_dir)
    container = setup.managed_container(args.name)
    if not container['State']['Running'] or container['Config']['Labels']['competition2.index'] != str(index):
        parser.error('selected container must be running with the selected index')
    endpoint = f"http://127.0.0.1:{container['Config']['Labels']['competition2.query_port']}"
    corpus = Corpus(args.database, args.embeddings)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.data.resolve()) + '.lock', timeout=0):
        lock_dir = ROOT / 'tmp/vespa'
        lock_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(lock_dir / 'setup.lock', timeout=0):
            state = collect(args, corpus, index, endpoint)
        corpus.close()
        if not state['groups']:
            raise ValueError('No ranking groups were retrieved')
        output = train(args, state)
        if args.deploy:
            deployment = argparse.Namespace(model=output / 'model.json', index_dir=index,
                                            name=args.name, timeout=300)
            with FileLock(lock_dir / 'setup.lock', timeout=0):
                setup.deploy_model(deployment)


if __name__ == '__main__':
    main()
