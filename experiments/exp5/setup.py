#!/usr/bin/env python3
"""Prepare the shared Vespa review index for EXP5."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def run(script, *arguments):
    command = [sys.executable, str(ROOT / script), *map(str, arguments)]
    print(f'Running {script}', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'tmp/vespa/index')
    parser.add_argument('--name', default='competition2-vespa')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--query-port', type=int, default=8080)
    parser.add_argument('--deploy-port', type=int, default=19071)
    parser.add_argument('--memory')
    parser.add_argument('--embedding-batch-size', type=int, default=128)
    parser.add_argument('--feed-workers', type=int, default=8)
    args = parser.parse_args()
    if min(args.embedding_batch_size, args.feed_workers) < 1:
        parser.error('batch size and workers must be positive')
    if not args.database.exists():
        if not (ROOT / 'tmp/data/train_split/train_review.jsonl').exists():
            run('src/create_train_split.py')
        run('src/build_yelp_db.py', '--output', args.database)
    startup = ['start', '--name', args.name, '--index-dir', args.index_dir, '--device', args.device,
               '--query-port', args.query_port, '--deploy-port', args.deploy_port]
    if args.memory:
        startup.extend(['--memory', args.memory])
    run('vespa/setup.py', *startup)
    run('vespa/prepare_embeddings.py', '--database', args.database, '--output', args.embeddings,
        '--batch-size', args.embedding_batch_size, '--device', args.device)
    run('vespa/feed_reviews.py', '--database', args.database, '--embeddings', args.embeddings,
        '--index-dir', args.index_dir, '--name', args.name, '--workers', args.feed_workers)
    print('EXP5 review index is ready', flush=True)


if __name__ == '__main__':
    main()
