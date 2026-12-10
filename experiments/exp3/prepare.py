"""Prepare EXP3 inputs from complete training histories."""

import argparse
import hashlib
import json
from pathlib import Path

from src.review_features import HISTORY_FEATURES, ROOT, History, business_star_vectors, static_vectors
from src.review_features import prepare as prepare_features


def prepare(database, output):
    return prepare_features(database, output, full_history=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/data/exp3/full_history')
    args = parser.parse_args()
    if args.output.exists():
        metadata = json.loads((args.output / 'metadata.json').read_text())
        with args.database.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if metadata.get('history_scope') != 'full_training_excluding_target_pair' or metadata['database_sha256'] != digest:
            raise ValueError('Existing cache does not match the database and full-history approach')
    else:
        metadata = prepare(args.database, args.output)
    print(f"Prepared {metadata['training_rows']:,} reviews in {args.output}")


if __name__ == '__main__':
    main()
