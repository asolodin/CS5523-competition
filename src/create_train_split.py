#!/usr/bin/env python3
"""Split training reviews by user–business pair, with a configurable holdout distribution."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / 'data/train_review.json'
DEFAULT_OUTPUT = ROOT / 'tmp/data/train_split'
DEFAULT_DISTRIBUTION = (5, 5, 10, 50, 30)


def rating_quotas(count, weights):
    total = sum(weights)
    expected = [count * weight / total for weight in weights]
    quotas = [math.floor(value) for value in expected]
    order = sorted(range(5), key=lambda i: (-(expected[i] - quotas[i]), i))
    for i in order[:count - sum(quotas)]:
        quotas[i] += 1
    return quotas


def read_pairs(path):
    """Use the final review in file order as each pair's holdout label."""
    pairs = {}
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for line in source:
            digest.update(line)
            review = json.loads(line)
            rating = review['stars']
            if isinstance(rating, bool) or rating not in (1, 2, 3, 4, 5):
                raise ValueError(f'invalid rating: {rating!r}')
            pairs[review['user_id'], review['business_id']] = int(rating)
    return pairs, digest.hexdigest()


def select_holdout(pairs, count, distribution, seed):
    """Keep all reviews of each pair together and retain every entity in training."""
    user_counts = Counter(user for user, _ in pairs)
    business_counts = Counter(business for _, business in pairs)
    quotas = rating_quotas(count, distribution)
    remaining = quotas.copy()
    candidates = sorted(pairs)
    random.Random(seed).shuffle(candidates)
    holdout = set()
    for user, business in candidates:
        if not any(remaining):
            break
        rating = pairs[user, business]
        if remaining[rating - 1] and user_counts[user] > 1 and business_counts[business] > 1:
            holdout.add((user, business))
            user_counts[user] -= 1
            business_counts[business] -= 1
            remaining[rating - 1] -= 1
    if any(remaining):
        raise ValueError(f'could not fill holdout quotas while retaining training histories: {remaining}')
    return holdout, quotas


def write_split(source_path, output, pairs, holdout, source_digest, fraction, distribution, seed, quotas):
    output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    counts = {'training_reviews': 0, 'holdout_reviews': 0}
    with source_path.open('rb') as source, \
         (output / 'train_review.jsonl').open('wb') as training, \
         (output / 'holdout_review.jsonl').open('wb') as heldout:
        for line in source:
            digest.update(line)
            review = json.loads(line)
            pair = review['user_id'], review['business_id']
            if pair in holdout:
                heldout.write(line)
                counts['holdout_reviews'] += 1
            else:
                training.write(line)
                counts['training_reviews'] += 1
    if digest.hexdigest() != source_digest:
        raise ValueError('training input changed during the split; output is incomplete')

    with (output / 'holdout_targets.jsonl').open('w', encoding='utf-8') as targets, \
         (output / 'holdout_ratings.jsonl').open('w', encoding='utf-8') as labels:
        for user, business in sorted(holdout):
            pair = {'user_id': user, 'business_id': business}
            targets.write(json.dumps(pair) + '\n')
            labels.write(json.dumps({**pair, 'stars': pairs[user, business]}) + '\n')

    manifest = {
        'source': str(source_path.resolve()), 'source_sha256': source_digest,
        'holdout_fraction_of_pairs': fraction, 'rating_weights': list(distribution), 'seed': seed,
        'rating_counts': dict(zip(map(str, range(1, 6)), quotas)),
        'training_pairs': len(pairs) - len(holdout), 'holdout_pairs': len(holdout),
        **counts,
        'label_method': 'last review in source file order',
        'coverage': 'every user and business has at least one training pair',
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT, help='training review JSONL')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='new output directory')
    parser.add_argument('--holdout-fraction', type=float, default=0.025, help='fraction of distinct pairs')
    parser.add_argument('--rating-distribution', type=float, nargs=5, default=DEFAULT_DISTRIBUTION,
                        metavar=('STAR_1', 'STAR_2', 'STAR_3', 'STAR_4', 'STAR_5'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.holdout_fraction < 1:
        parser.error('--holdout-fraction must be between 0 and 1')
    if any(not math.isfinite(w) or w < 0 for w in args.rating_distribution) or sum(args.rating_distribution) <= 0:
        parser.error('--rating-distribution must contain nonnegative weights with a positive total')
    if args.output.exists():
        parser.error(f'output directory already exists: {args.output}')
    if not args.output.resolve().is_relative_to((ROOT / 'tmp/data').resolve()):
        parser.error('output must be inside tmp/data')

    pairs, digest = read_pairs(args.input)
    count = int(len(pairs) * args.holdout_fraction + 0.5)
    holdout, quotas = select_holdout(pairs, count, args.rating_distribution, args.seed)
    manifest = write_split(args.input, args.output, pairs, holdout, digest,
                           args.holdout_fraction, args.rating_distribution, args.seed, quotas)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
