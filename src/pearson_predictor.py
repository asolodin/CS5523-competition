"""Business Pearson rating predictor."""

from contextlib import closing
import math
import sqlite3

from src.business_similarity import prepare_cache


class Exp1:
    """Training-derived data used by the public prediction function."""

    def __init__(self, database, workers=12, min_common=3, max_neighbors=10):
        self.min_common = min_common
        self.max_neighbors = max_neighbors
        self.cache_path = prepare_cache(database, workers)
        self.cache = sqlite3.connect(self.cache_path.resolve().as_uri() + '?mode=ro', uri=True)
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            self.users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
            self.businesses = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
        self.global_mean = self.cache.execute('SELECT AVG(rating) FROM ratings').fetchone()[0]
        if self.global_mean is None:
            raise ValueError('training reviews are empty')

    def close(self):
        self.cache.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def predict_one(model, user_id, business_id):
    """Return a rating, selected-neighbor count, and selector features for one pair."""
    user = model.users.get(user_id)
    business = model.businesses.get(business_id)
    history = model.cache.execute('SELECT business_id_num, rating FROM ratings WHERE user_id_num=?', (user,)).fetchall()
    neighbors = []
    if business is not None:
        for other, rating in history:
            if other == business:
                continue
            b1, b2 = sorted((business, other))
            match = model.cache.execute('''SELECT correlation, co_rater_count FROM similarity
                WHERE b1=? AND b2=? AND co_rater_count>=? AND correlation>0''',
                (b1, b2, model.min_common)).fetchone()
            if match:
                correlation, count = match
                neighbors.append({'business_id_num': other, 'rating': rating,
                                  'similarity': float(f'{correlation:.3f}'), 'co_rater_count': count})
    neighbors.sort(key=lambda row: (-row['similarity'], row['business_id_num']))
    eligible = len(neighbors)
    neighbors = neighbors[:model.max_neighbors]
    weight = math.fsum(row['similarity'] for row in neighbors)
    if weight >= 0.0001:
        prediction = math.fsum(row['similarity'] * row['rating'] for row in neighbors) / weight
        method = 'pearson'
    elif history:
        prediction = math.fsum(rating for _, rating in history) / len(history)
        method = 'user_mean'
    else:
        prediction = model.cache.execute('SELECT AVG(rating) FROM ratings WHERE business_id_num=?', (business,)).fetchone()[0]
        method = 'business_mean' if prediction is not None else 'global_mean'
        if prediction is None:
            prediction = model.global_mean
    if neighbors:
        mean_count = math.fsum(row['co_rater_count'] for row in neighbors) / len(neighbors)
        if weight:
            mean = math.fsum(row['similarity'] * row['rating'] for row in neighbors) / weight
            variance = math.fsum(row['similarity'] * (row['rating'] - mean) ** 2 for row in neighbors) / weight
            rating_std = math.sqrt(variance)
        else:
            rating_std = 0.0
    else:
        mean_count = rating_std = 0.0
    return {'user_id': user_id, 'business_id': business_id, 'stars': round(prediction, 1), 'method': method,
            'neighbor_count': len(neighbors), 'eligible_neighbors': eligible, 'neighbors': neighbors,
            'mean_co_rater_count': mean_count, 'weighted_rating_std': rating_std}


