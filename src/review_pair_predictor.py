"""Review-pair similarity prediction shared by rating experiments."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
import math
import sqlite3

import numpy as np
import torch

from src.baseline_predictor import predict as baseline_predict, training_means


def load_embeddings(database, directory, device):
    manifest = json.loads((directory / 'manifest.json').read_text())
    with database.open('rb') as stream:
        database_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if not manifest['complete'] or manifest['database_sha256'] != database_hash:
        raise ValueError('The review embeddings do not match the database')
    vectors = torch.from_numpy(np.load(directory / 'reviews.npy', mmap_mode='c'))
    if device.type == 'cuda':
        free, _ = torch.cuda.mem_get_info(device)
        if free >= vectors.numel() * vectors.element_size() + 2 * 1024**3:
            vectors = vectors.to(device)
    return vectors


def load_categories(database, clusters, distances):
    metadata = json.loads((distances / 'metadata.json').read_text())
    with database.open('rb') as stream:
        database_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    with clusters.open('rb') as stream:
        cluster_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if metadata['database_sha256'] != database_hash or metadata['clusters_sha256'] != cluster_hash:
        raise ValueError('The category clusters and distances do not match the database')
    with np.load(clusters) as cluster_data:
        assignments = cluster_data['assignments']
        centers = cluster_data['centers']
    center_distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    missing_distance = float(np.median(center_distances[np.triu_indices(len(centers), 1)]))
    return assignments, center_distances, missing_distance, np.load(distances / 'has_categories.npy', mmap_mode='r')


def load_histories(database, targets, assignments, has_categories):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
        businesses = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
        wanted_users = {users[row['user_id']] for row in targets if row['user_id'] in users}
        wanted_businesses = {businesses[row['business_id']] for row in targets if row['business_id'] in businesses}
        user_reviews, business_reviews = defaultdict(list), defaultdict(list)
        for review, user, business, stars in db.execute(
                'SELECT review_id_num, user_id_num, business_id_num, stars FROM train_review'):
            if user in wanted_users:
                user_reviews[user].append((review, business, stars))
            if business in wanted_businesses:
                business_reviews[business].append((review, stars))
    cases = []
    for target in targets:
        user = user_reviews[users[target['user_id']]] if target['user_id'] in users else []
        business_num = businesses.get(target['business_id'])
        business = business_reviews[business_num] if business_num is not None else []
        cluster = int(assignments[business_num]) if business_num is not None and has_categories[business_num] else None
        cases.append({'target': target, 'user_reviews': user, 'business_reviews': business,
                      'target_cluster': cluster})
    return cases


def batches(cases, max_batch_size, max_comparisons):
    """Group similarly sized matrices while bounding padded computation."""
    active = [case for case in cases if case['user_reviews'] and case['business_reviews']]
    active.sort(key=lambda case: (len(case['user_reviews']), len(case['business_reviews'])))
    batch, max_users, max_business = [], 0, 0
    for case in active:
        users, business = len(case['user_reviews']), len(case['business_reviews'])
        new_users, new_business = max(max_users, users), max(max_business, business)
        if batch and (len(batch) >= max_batch_size or (len(batch) + 1) * new_users * new_business > max_comparisons):
            yield batch
            batch, max_users, max_business = [], 0, 0
        batch.append(case)
        max_users, max_business = max(max_users, users), max(max_business, business)
    if batch:
        yield batch


def predict_matrix(scores, user_reviews, business_reviews, baseline, fraction, shrinkage, include_matches=False):
    """Select the top fraction of eligible pairs within each rating group."""
    values, rows, columns = [], [], []
    for group in ((1, 2), (3, 4), (5,)):
        users = [i for i, review in enumerate(user_reviews) if review[2] in group]
        businesses = [i for i, review in enumerate(business_reviews) if review[1] in group]
        if not users or not businesses:
            continue
        user_ids = [user_reviews[i][0] for i in users]
        business_ids = [business_reviews[i][0] for i in businesses]
        eligible = len(users) * len(businesses) - len(set(user_ids) & set(business_ids))
        if not eligible:
            continue
        user_indices = torch.tensor(users, device=scores.device)
        business_indices = torch.tensor(businesses, device=scores.device)
        group_scores = scores.index_select(0, user_indices).index_select(1, business_indices)
        user_review_ids = torch.tensor(user_ids, device=scores.device)
        business_review_ids = torch.tensor(business_ids, device=scores.device)
        group_scores = group_scores.masked_fill(user_review_ids[:, None] == business_review_ids[None, :], -torch.inf)
        similarities, indices = torch.topk(group_scores.reshape(-1), math.ceil(eligible * fraction), sorted=False)
        values.append(similarities)
        rows.append(user_indices[torch.div(indices, len(businesses), rounding_mode='floor')])
        columns.append(business_indices[indices.remainder(len(businesses))])
    similarities = torch.cat(values) if values else scores.new_empty(0)
    business_indices = torch.cat(columns) if columns else torch.empty(0, device=scores.device, dtype=torch.long)
    count = similarities.numel()
    weights = torch.zeros(scores.shape[1], device=scores.device, dtype=scores.dtype)
    weights.scatter_reduce_(0, business_indices, similarities.clamp(0, 1), reduce='amax', include_self=True)
    selected = torch.zeros(scores.shape[1], device=scores.device, dtype=torch.bool)
    selected.scatter_(0, business_indices, True)
    pool_size = int(selected.sum().item())
    total = float(weights.sum().item())
    pool_rating = None
    confidence = 0.0
    prediction = baseline
    if total:
        ratings = torch.as_tensor([review[1] for review in business_reviews], device=scores.device, dtype=weights.dtype)
        pool_rating = float((weights @ ratings).item()) / total
        confidence = total / (pool_size + shrinkage)
        prediction = confidence * pool_rating + (1 - confidence) * baseline
    result = {'stars': prediction, 'pool_rating': pool_rating, 'pool_size': pool_size,
              'pair_count': scores.numel(), 'selected_pairs': count, 'confidence': confidence}
    if include_matches:
        user_indices = torch.cat(rows) if rows else torch.empty(0, device=scores.device, dtype=torch.long)
        result['matches'] = list(zip(user_indices.cpu().tolist(), business_indices.cpu().tolist(),
                                     similarities.cpu().tolist(), strict=True))
    return result


def category_distances(user_reviews, target_cluster, assignments, center_distances, missing_distance):
    if target_cluster is None:
        return [0.0] * len(user_reviews)
    return [center_distances[target_cluster, assignments[business]] if assignments[business] >= 0 else missing_distance
            for _, business, _ in user_reviews]


def predict_batch(batch, vectors, device, fraction, shrinkage, assignments, center_distances,
                  missing_distance, penalty_strength, include_matches=False):
    max_users = max(len(case['user_reviews']) for case in batch)
    max_business = max(len(case['business_reviews']) for case in batch)
    user_ids = torch.zeros((len(batch), max_users), dtype=torch.long, device=vectors.device)
    business_ids = torch.zeros((len(batch), max_business), dtype=torch.long, device=vectors.device)
    for index, case in enumerate(batch):
        users = [review for review, _, _ in case['user_reviews']]
        businesses = [review for review, _ in case['business_reviews']]
        user_ids[index, :len(users)] = torch.as_tensor(users, device=vectors.device)
        business_ids[index, :len(businesses)] = torch.as_tensor(businesses, device=vectors.device)
    users = vectors[user_ids].to(device)
    businesses = vectors[business_ids].to(device)
    scores = torch.bmm(users, businesses.transpose(1, 2))
    for index, case in enumerate(batch):
        u, b = len(case['user_reviews']), len(case['business_reviews'])
        distances = category_distances(case['user_reviews'], case['target_cluster'], assignments,
                                       center_distances, missing_distance)
        penalty = torch.as_tensor(distances, device=device, dtype=scores.dtype)[:, None] * penalty_strength
        adjusted = scores[index, :u, :b] - penalty
        case.update(predict_matrix(adjusted, case['user_reviews'], case['business_reviews'],
                                   case['baseline'], fraction, shrinkage, include_matches))
        if include_matches:
            raw_scores = scores[index, :u, :b].cpu().numpy()
            case['matches'] = [{'user_review_id_num': case['user_reviews'][user][0],
                                'business_review_id_num': case['business_reviews'][business][0],
                                'cosine_similarity': float(raw_scores[user, business]),
                                'score': similarity} for user, business, similarity in case['matches']]


def predict_review_ratings(database, targets, embeddings, clusters, distances, device='auto',
                           batch_size=32, max_comparisons=4000000, threads=4,
                           fraction=.025, shrinkage=5, penalty=.4):
    """Return review-pair predictions in the same order as the targets."""
    torch.set_num_threads(threads)
    device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else
                          'cpu' if device == 'auto' else device)
    assignments, center_distances, missing_distance, has_categories = load_categories(database, clusters, distances)
    cases = load_histories(database, targets, assignments, has_categories)
    baseline = baseline_predict(targets, *training_means(database))
    for case, prediction in zip(cases, baseline, strict=True):
        case['baseline'] = prediction['stars']
        case.update(stars=prediction['stars'], pool_rating=None, pool_size=0, pair_count=0,
                    selected_pairs=0, confidence=0.0)
    vectors = load_embeddings(database, embeddings, device)
    with torch.inference_mode():
        for batch in batches(cases, batch_size, max_comparisons):
            predict_batch(batch, vectors, device, fraction, shrinkage, assignments,
                          center_distances, missing_distance, penalty)
    return [case['stars'] for case in cases]


