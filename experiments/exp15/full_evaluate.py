#!/usr/bin/env python3
"""Evaluate EXP15 over all target pairs using independent parallel batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from src.evaluation import evaluate, read_rows


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/exp15/results')
    parser.add_argument('--batch-size', type=int, default=200)
    parser.add_argument('--parallel-batches', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    work = ROOT / 'tmp/evaluation/exp15' / run
    work.mkdir(parents=True)
    targets = read_rows(args.targets)
    batches = []
    for start in range(0, len(targets), args.batch_size):
        path = work / f'batch-{start // args.batch_size:04}.jsonl'
        with path.open('w') as stream:
            for row in targets[start:start + args.batch_size]:
                stream.write(json.dumps(row) + '\n')
        batches.append(path)

    def run_batch(path):
        output = work / path.stem
        command = [sys.executable, '-m', 'experiments.exp15.run', '--targets', str(path),
                   '--labels', str(args.labels), '--sample-size', str(len(read_rows(path))),
                   '--model', str(args.model), '--workers', str(args.workers), '--output', str(output)]
        with (work / f'{path.stem}.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        return next(output.glob('run-*/predictions.jsonl'))

    with ThreadPoolExecutor(max_workers=args.parallel_batches) as executor:
        predictions = [row for path in executor.map(run_batch, batches) for row in read_rows(path)]
    output = args.output / run
    output.mkdir(parents=True)
    with (output / 'predictions.jsonl').open('w') as stream:
        for row in predictions:
            stream.write(json.dumps(row) + '\n')
    summary = {'model': str(args.model.resolve()), 'targets': str(args.targets.resolve()),
               'labels': str(args.labels.resolve()), 'metrics': evaluate(predictions, read_rows(args.labels)),
               'output': str(output.resolve())}
    (output / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
