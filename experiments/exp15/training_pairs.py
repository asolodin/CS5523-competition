#!/usr/bin/env python3
"""Create one latest-file-order training label per user–business pair."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/data/exp15/full_training')
    args = parser.parse_args()
    output = args.output / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    query = '''SELECT u.user_id, b.business_id, r.stars
        FROM train_review r
        JOIN (SELECT MAX(review_id_num) AS review_id_num FROM train_review
              GROUP BY user_id_num, business_id_num) latest USING (review_id_num)
        JOIN users u USING (user_id_num) JOIN businesses b USING (business_id_num)
        ORDER BY r.review_id_num'''
    count = 0
    with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as db, \
            (output / 'targets.jsonl').open('w') as targets, (output / 'ratings.jsonl').open('w') as ratings:
        for user, business, stars in db.execute(query):
            pair = {'user_id': user, 'business_id': business}
            targets.write(json.dumps(pair) + '\n')
            ratings.write(json.dumps({**pair, 'stars': stars}) + '\n')
            count += 1
    print(json.dumps({'output': str(output), 'pairs': count}), flush=True)


if __name__ == '__main__':
    main()
