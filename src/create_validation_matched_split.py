#!/usr/bin/env python3
"""Create a training-derived split that approximates validation-set statistics."""

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np

from src.create_train_split import rating_quotas
from src.evaluation import read_rows

ROOT = Path(__file__).resolve().parents[1]
STARS = np.arange(1, 6, dtype=np.float64)
USER_EDGES = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
BUSINESS_EDGES = np.array([0, 1, 5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200])
MEAN_EDGES = np.array([0, 1, 2, 2.5, 3, 3.5, 4, 4.25, 4.5, 4.75, 5])
STD_EDGES = np.array([0, .25, .5, .75, 1, 1.25, 1.5, 2])
FRACTION_EDGES = np.array([0, .05, .1, .2, .35, .5, .75, 1])
GAP_EDGES = np.array([-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20])


def keyed(rows):
    result = {(row['user_id'], row['business_id']): row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate user–business pairs')
    return result


def date_parts(value):
    if not value:
        return 0, 0, 0
    parsed = date.fromisoformat(value[:10])
    return parsed.toordinal(), parsed.year, (parsed.month - 1) // 3 + 1


def load_ids(database, clusters):
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
        businesses = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
    metadata = json.loads((clusters.parent / 'results.json').read_text())
    with database.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if metadata['database_sha256'] != digest:
        raise ValueError('Business clusters do not match the supplied database')
    with np.load(clusters) as data:
        assignments = data['assignments']
        cluster_count = len(data['centers'])
    return users, businesses, assignments, cluster_count, digest


def read_training(path, users, businesses, validation):
    user_ratings = np.zeros((len(users), 5), dtype=np.int32)
    business_ratings = np.zeros((len(businesses), 5), dtype=np.int32)
    user_days = np.zeros(len(users), dtype=np.int64)
    business_days = np.zeros(len(businesses), dtype=np.int64)
    pair_records = {}
    validation_train_ids = defaultdict(set)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            user, business = row['user_id'], row['business_id']
            rating = row['stars']
            if isinstance(rating, bool) or rating not in (1, 2, 3, 4, 5):
                raise ValueError(f'Invalid rating: {rating}')
            star = int(rating)
            u, b = users[user], businesses[business]
            day, year, quarter = date_parts(row['date'])
            key = u, b
            if key not in pair_records:
                pair_records[key] = [star, day, year, quarter, [0, 0, 0, 0, 0], 0]
            record = pair_records[key]
            record[:4] = [star, day, year, quarter]
            record[4][star - 1] += 1
            record[5] += day
            user_ratings[u, star - 1] += 1
            business_ratings[b, star - 1] += 1
            user_days[u] += day
            business_days[b] += day
            key_string = user, business
            if key_string in validation:
                validation_train_ids[key_string].add(row['review_id'])
    pairs = list(pair_records)
    records = list(pair_records.values())
    arrays = {
        'users': np.fromiter((p[0] for p in pairs), dtype=np.int32, count=len(pairs)),
        'businesses': np.fromiter((p[1] for p in pairs), dtype=np.int32, count=len(pairs)),
        'ratings': np.fromiter((r[0] for r in records), dtype=np.int8, count=len(pairs)),
        'days': np.fromiter((r[1] for r in records), dtype=np.int32, count=len(pairs)),
        'years': np.fromiter((r[2] for r in records), dtype=np.int16, count=len(pairs)),
        'quarters': np.fromiter((r[3] for r in records), dtype=np.int8, count=len(pairs)),
        'pair_ratings': np.asarray([r[4] for r in records], dtype=np.int32),
        'pair_days': np.fromiter((r[5] for r in records), dtype=np.int64, count=len(pairs)),
    }
    return pairs, pair_records, arrays, user_ratings, business_ratings, user_days, business_days, validation_train_ids, digest.hexdigest()


def estimate_validation_dates(path, validation, training_ids):
    last_any, last_unseen = {}, {}
    matches, unseen = Counter(), Counter()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            key = row['user_id'], row['business_id']
            if key not in validation or row['stars'] != validation[key]['stars']:
                continue
            matches[key] += 1
            last_any[key] = row['date']
            if row['review_id'] not in training_ids.get(key, ()):
                unseen[key] += 1
                last_unseen[key] = row['date']
    dates = [date_parts(last_unseen.get(key, last_any.get(key))) for key in validation]
    quality = {
        'pairs': len(validation), 'date_found': len(matches), 'missing': len(validation) - len(matches),
        'with_nontraining_match': len(unseen), 'only_training_matches': len(matches) - len(unseen),
        'multiple_rating_matches': sum(n > 1 for n in matches.values()),
        'multiple_nontraining_matches': sum(n > 1 for n in unseen.values()),
        'rule': 'last matching rating in reference file order, preferring a review absent from the full training input',
    }
    return np.asarray(dates, dtype=np.int32), quality, digest.hexdigest()


def history_values(hist, day_sums, target_days):
    count = hist.sum(axis=1)
    avg = np.divide(hist @ STARS, count, out=np.zeros(len(count)), where=count > 0)
    square = np.divide(hist @ (STARS ** 2), count, out=np.zeros(len(count)), where=count > 0)
    std = np.sqrt(np.maximum(0, square - avg ** 2))
    fractions = np.divide(hist, count[:, None], out=np.zeros(hist.shape, dtype=np.float64), where=count[:, None] > 0)
    average_day = np.divide(day_sums, count, out=np.zeros(len(count)), where=count > 0)
    gap = np.where((count > 0) & (target_days > 0), (target_days - average_day) / 365.25, 0.)
    return count, avg, std, fractions, gap


def feature_bins(ratings, users, businesses, pair_ratings, pair_days, days, years, quarters,
                 user_ratings, business_ratings, user_days, business_days, assignments, cluster_count):
    user_hist = user_ratings[users] - pair_ratings
    business_hist = business_ratings[businesses] - pair_ratings
    if np.any(user_hist < 0) or np.any(business_hist < 0):
        raise ValueError('Pair counts exceed history')
    u_n, u_avg, u_std, u_frac, u_gap = history_values(user_hist, user_days[users] - pair_days, days)
    b_n, b_avg, b_std, b_frac, b_gap = history_values(business_hist, business_days[businesses] - pair_days, days)
    cluster = assignments[businesses].astype(np.int32)
    cluster[cluster < 0] = cluster_count
    out = {
        'rating': ratings.astype(np.int32) - 1,
        'user_count': np.searchsorted(USER_EDGES, u_n, side='right'),
        'business_count': np.searchsorted(BUSINESS_EDGES, b_n, side='right'),
        'user_mean': np.searchsorted(MEAN_EDGES, u_avg, side='right'),
        'business_mean': np.searchsorted(MEAN_EDGES, b_avg, side='right'),
        'user_std': np.searchsorted(STD_EDGES, u_std, side='right'),
        'business_std': np.searchsorted(STD_EDGES, b_std, side='right'),
        'user_gap': np.searchsorted(GAP_EDGES, u_gap, side='right'),
        'business_gap': np.searchsorted(GAP_EDGES, b_gap, side='right'),
        'cluster': cluster,
        'year': np.clip(years, 2000, 2030) - 2000,
        'quarter': quarters,
    }
    for i in range(5):
        out[f'user_fraction_{i + 1}'] = np.searchsorted(FRACTION_EDGES, u_frac[:, i], side='right')
        out[f'business_fraction_{i + 1}'] = np.searchsorted(FRACTION_EDGES, b_frac[:, i], side='right')
    rating = out['rating']
    out['rating_cluster'] = rating * (cluster_count + 1) + cluster
    out['rating_user_count'] = rating * (len(USER_EDGES) + 1) + out['user_count']
    out['rating_business_count'] = rating * (len(BUSINESS_EDGES) + 1) + out['business_count']
    out['rating_year'] = rating * 31 + out['year']
    out['user_business_count'] = out['user_count'] * (len(BUSINESS_EDGES) + 1) + out['business_count']
    return out, (u_n, b_n)


def target_histograms(features, known_dates, bins):
    output = {}
    for name, values in features.items():
        if name in ('year', 'quarter', 'rating_year', 'user_gap', 'business_gap'):
            values = values[known_dates]
        counts = np.bincount(values, minlength=bins[name]).astype(np.float64)
        if counts.sum():
            output[name] = counts / counts.sum()
    return output


def feature_weights(features):
    weights = {name: .35 for name in features}
    weights.update(rating=1.0, user_count=1.5, business_count=1.5, user_mean=1.0, business_mean=1.0,
                   user_std=.5, business_std=.5, user_gap=.6, business_gap=.6, cluster=1.5,
                   year=1.3, quarter=.4, rating_cluster=.6, rating_user_count=.7,
                   rating_business_count=.7, rating_year=.6, user_business_count=.8)
    return weights


def rake(candidate, targets, strengths, iterations):
    count = len(candidate['rating'])
    weights = np.ones(count, dtype=np.float64)
    for _ in range(iterations):
        for name, target in targets.items():
            bins = candidate[name]
            current = np.bincount(bins, weights=weights, minlength=len(target))
            current /= current.sum()
            ratio = np.divide(target, current, out=np.ones_like(target), where=current > 0)
            update = np.clip(ratio[bins], .2, 5.) ** (.2 * strengths[name])
            weights *= update
        weights = np.clip(weights, 1e-8, 1e8)
        weights /= weights.mean()
    return weights


def select_pairs(arrays, weights, quotas, n_users, n_businesses, seed):
    users, businesses, ratings = arrays['users'], arrays['businesses'], arrays['ratings']
    user_remaining = np.bincount(users, minlength=n_users)
    business_remaining = np.bincount(businesses, minlength=n_businesses)
    remaining = list(quotas)
    random = np.random.default_rng(seed)
    keys = -np.log(np.maximum(random.random(len(weights)), np.finfo(float).tiny)) / weights
    order = np.argsort(keys, kind='stable')
    selected = []
    for index in order:
        u, b, rating = int(users[index]), int(businesses[index]), int(ratings[index])
        if remaining[rating - 1] and user_remaining[u] > 1 and business_remaining[b] > 1:
            selected.append(int(index))
            remaining[rating - 1] -= 1
            user_remaining[u] -= 1
            business_remaining[b] -= 1
            if not any(remaining):
                break
    if any(remaining):
        raise ValueError(f'Unable to fill rating quotas while retaining training histories: {remaining}')
    return np.asarray(selected, dtype=np.int32)


def after_holdout(arrays, selected, user_ratings, business_ratings, user_days, business_days):
    u, b = arrays['users'][selected], arrays['businesses'][selected]
    ratings, days = arrays['pair_ratings'][selected], arrays['pair_days'][selected]
    ur, br, ud, bd = user_ratings.copy(), business_ratings.copy(), user_days.copy(), business_days.copy()
    np.add.at(ur, u, -ratings)
    np.add.at(br, b, -ratings)
    np.add.at(ud, u, -days)
    np.add.at(bd, b, -days)
    if np.any((user_ratings.sum(axis=1) > 0) & (ur.sum(axis=1) == 0)):
        raise ValueError('A training user lost all reviews')
    if np.any((business_ratings.sum(axis=1) > 0) & (br.sum(axis=1) == 0)):
        raise ValueError('A training business lost all reviews')
    return ur, br, ud, bd


def validation_arrays(validation, users, businesses, pair_records, pairs, dates):
    items = list(validation.items())
    u = np.asarray([users[key[0]] for key, _ in items], dtype=np.int32)
    b = np.asarray([businesses[key[1]] for key, _ in items], dtype=np.int32)
    ratings = np.asarray([row['stars'] for _, row in items], dtype=np.int8)
    pair_ratings = np.zeros((len(items), 5), dtype=np.int32)
    pair_days = np.zeros(len(items), dtype=np.int64)
    pair_indexes = np.full(len(items), -1, dtype=np.int32)
    indices = {key: i for i, key in enumerate(pairs)}
    for i, (key, _) in enumerate(items):
        num_key = users[key[0]], businesses[key[1]]
        if num_key in pair_records:
            pair_ratings[i] = pair_records[num_key][4]
            pair_days[i] = pair_records[num_key][5]
            pair_indexes[i] = indices[num_key]
    return {'users': u, 'businesses': b, 'ratings': ratings, 'pair_ratings': pair_ratings,
            'pair_days': pair_days, 'pair_indexes': pair_indexes, 'days': dates[:, 0],
            'years': dates[:, 1], 'quarters': dates[:, 2]}


def make_bins(data, ur, br, ud, bd, assignments, cluster_count):
    return feature_bins(data['ratings'], data['users'], data['businesses'], data['pair_ratings'], data['pair_days'],
                        data['days'], data['years'], data['quarters'], ur, br, ud, bd, assignments, cluster_count)


def trial(arrays, selected, val, ur, br, ud, bd, assignments, cluster_count, strengths):
    ur, br, ud, bd = after_holdout(arrays, selected, ur, br, ud, bd)
    h = {key: arrays[key][selected] for key in ('users', 'businesses', 'ratings', 'days', 'years', 'quarters')}
    h['pair_ratings'] = np.zeros((len(selected), 5), dtype=np.int32)
    h['pair_days'] = np.zeros(len(selected), dtype=np.int64)
    remaining = np.ones(len(val['ratings']), dtype=bool)
    valid_indexes = val['pair_indexes'] >= 0
    remaining[valid_indexes] = ~np.isin(val['pair_indexes'][valid_indexes], selected)
    v = dict(val)
    v['pair_ratings'] = val['pair_ratings'] * remaining[:, None]
    v['pair_days'] = val['pair_days'] * remaining
    hb, hcounts = make_bins(h, ur, br, ud, bd, assignments, cluster_count)
    vb, vcounts = make_bins(v, ur, br, ud, bd, assignments, cluster_count)
    known = val['days'] > 0
    sizes = {name: max(int(hb[name].max(initial=0)), int(vb[name].max(initial=0))) + 1 for name in hb}
    hdist = target_histograms(hb, np.ones(len(selected), dtype=bool), sizes)
    vdist = target_histograms(vb, known, sizes)
    deviations = {name: float(np.abs(hdist[name] - vdist[name]).sum() / 2) for name in vdist}
    score = sum(strengths[k] * deviations[k] for k in deviations) / sum(strengths[k] for k in deviations)
    return score, deviations, hcounts, vcounts


def write_split(source, output, arrays, selected, pairs, source_hash, manifest):
    output.mkdir(parents=True, exist_ok=False)
    holdout = {pairs[i] for i in selected}
    user_ids = manifest.pop('_user_ids')
    business_ids = manifest.pop('_business_ids')
    counts = {'training_reviews': 0, 'holdout_reviews': 0}
    digest = hashlib.sha256()
    with source.open('rb') as input_stream, (output / 'train_review.jsonl').open('wb') as train, \
            (output / 'holdout_review.jsonl').open('wb') as heldout:
        for line in input_stream:
            digest.update(line)
            row = json.loads(line)
            key = user_ids[row['user_id']], business_ids[row['business_id']]
            if key in holdout:
                heldout.write(line)
                counts['holdout_reviews'] += 1
            else:
                train.write(line)
                counts['training_reviews'] += 1
    if digest.hexdigest() != source_hash:
        raise ValueError('Training source changed during split')
    reverse_users = {number: name for name, number in user_ids.items()}
    reverse_businesses = {number: name for name, number in business_ids.items()}
    selected_rows = sorted((reverse_users[arrays['users'][i]], reverse_businesses[arrays['businesses'][i]],
                            int(arrays['ratings'][i])) for i in selected)
    with (output / 'holdout_targets.jsonl').open('w') as targets, (output / 'holdout_ratings.jsonl').open('w') as labels:
        for user, business, stars in selected_rows:
            item = {'user_id': user, 'business_id': business}
            targets.write(json.dumps(item) + '\n')
            labels.write(json.dumps({**item, 'stars': stars}) + '\n')
    manifest.update(counts)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date-reference', type=Path, required=True)
    parser.add_argument('--train', type=Path, default=ROOT / 'data/train_review.json')
    parser.add_argument('--validation-targets', type=Path, default=ROOT / 'data/val_review.json')
    parser.add_argument('--validation-labels', type=Path, default=ROOT / 'data/val_review_ratings.json')
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--clusters', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/data/validation_matched_split')
    parser.add_argument('--fraction', type=float, default=.025)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--trials', type=int, default=4)
    parser.add_argument('--iterations', type=int, default=8)
    args = parser.parse_args()
    if not 0 < args.fraction < 1 or min(args.trials, args.iterations) < 1:
        parser.error('fraction must be in (0, 1); trials and iterations must be positive')
    if not args.output.resolve().is_relative_to((ROOT / 'tmp/data').resolve()):
        parser.error('output must be within tmp/data')
    if args.clusters is None:
        candidates = sorted((ROOT / 'tmp/artifacts/exp14').glob('run-*/clusters.npz'))
        if not candidates:
            parser.error('business clusters are required')
        args.clusters = candidates[-1]

    validation = keyed(read_rows(args.validation_labels))
    targets = keyed(read_rows(args.validation_targets))
    if validation.keys() != targets.keys():
        raise ValueError('Validation targets and labels do not match')
    users, businesses, assignments, cluster_count, database_hash = load_ids(args.database, args.clusters)
    print('Reading full training reviews', flush=True)
    pairs, records, arrays, ur, br, ud, bd, train_ids, source_hash = read_training(args.train, users, businesses, validation)
    print('Estimating validation dates from the supplied reference', flush=True)
    dates, date_quality, reference_hash = estimate_validation_dates(args.date_reference, validation, train_ids)
    val = validation_arrays(validation, users, businesses, records, pairs, dates)
    candidate, _ = make_bins(arrays, ur, br, ud, bd, assignments, cluster_count)
    validation_bins, _ = make_bins(val, ur, br, ud, bd, assignments, cluster_count)
    bin_sizes = {name: max(int(candidate[name].max(initial=0)), int(validation_bins[name].max(initial=0))) + 1
                 for name in candidate}
    targets = target_histograms(validation_bins, val['days'] > 0, bin_sizes)
    strengths = feature_weights(candidate)
    print('Calibrating training-sample weights to validation statistics', flush=True)
    weights = rake(candidate, targets, strengths, args.iterations)
    count = int(len(pairs) * args.fraction + .5)
    rating_counts = np.bincount(val['ratings'], minlength=6)[1:6].tolist()
    quotas = rating_quotas(count, rating_counts)
    best = None
    for offset in range(args.trials):
        selected = select_pairs(arrays, weights, quotas, len(users), len(businesses), args.seed + offset)
        score, deviations, holdout_counts, validation_counts = trial(
            arrays, selected, val, ur, br, ud, bd, assignments, cluster_count, strengths)
        print(f'Trial {offset + 1}/{args.trials}: distribution discrepancy {score:.6f}', flush=True)
        if best is None or score < best[0]:
            best = (score, deviations, holdout_counts, validation_counts, selected, args.seed + offset)
    score, deviations, holdout_counts, validation_counts, selected, selected_seed = best
    name = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / name
    manifest = {
        'training_source_sha256': source_hash, 'date_reference_sha256': reference_hash,
        'database_sha256': database_hash, 'clusters': str(args.clusters.resolve()),
        'fraction_of_pairs': args.fraction, 'holdout_pairs': len(selected),
        'training_pairs': len(pairs) - len(selected),
        'rating_counts': dict(zip(map(str, range(1, 6)), quotas)),
        'validation_rating_counts': dict(zip(map(str, range(1, 6)), rating_counts)),
        'holdout_cluster_counts': dict(Counter(map(str, assignments[arrays['businesses'][selected]]))),
        'validation_cluster_counts': dict(Counter(map(str, assignments[val['businesses']]))),
        'holdout_year_counts': dict(Counter(map(str, arrays['years'][selected]))),
        'validation_estimated_year_counts': dict(Counter(map(str, val['years'][val['days'] > 0]))),
        'date_estimation': date_quality, 'iterations': args.iterations, 'trials': args.trials,
        'seed': selected_seed, 'matching_discrepancy': score, 'feature_total_variation': deviations,
        'median_user_reviews': {'holdout': float(np.median(holdout_counts[0])),
                                'validation': float(np.median(validation_counts[0]))},
        'median_business_reviews': {'holdout': float(np.median(holdout_counts[1])),
                                    'validation': float(np.median(validation_counts[1]))},
        'training_coverage': 'each user and business retains at least one pair',
        'label_method': 'last review in training file order',
        '_user_ids': users, '_business_ids': businesses,
    }
    print(f'Writing split to {output}', flush=True)
    manifest = write_split(args.train, output, arrays, selected, pairs, source_hash, manifest)
    print(json.dumps({'output': str(output), **manifest}, indent=2), flush=True)


if __name__ == '__main__':
    main()

