"""Build the business similarity cache."""

import argparse
from pathlib import Path

from src.business_similarity import (
    ROOT, Pearson, build_pairs, calculate_batch, fingerprint, initialize_worker,
    prepare_cache, prepare_ratings,
)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    print(prepare_cache(args.database, args.workers))
