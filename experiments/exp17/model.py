"""Neighbor-aware weighted linear rating selector."""

import numpy as np


def neighborhood_features(details):
    return np.asarray([[row['neighbor_count'], np.log1p(row['mean_co_rater_count']),
                        row['weighted_rating_std']] for row in details], dtype=np.float64)


def design(bases, features):
    return np.column_stack((np.ones(len(bases)), bases, features))


def fit(bases, features, ratings, rating_weights):
    groups = np.digitize(features[:, 0], [4, 10])
    coefficients = []
    for group in range(3):
        chosen = groups == group
        weights = np.sqrt(np.asarray(rating_weights)[ratings[chosen].astype(int) - 1])
        matrix = design(bases[chosen], features[chosen])
        coefficients.append(np.linalg.lstsq(matrix * weights[:, None], ratings[chosen] * weights, rcond=None)[0])
    return np.asarray(coefficients)


def predict(bases, features, coefficients):
    groups = np.digitize(features[:, 0], [4, 10])
    ratings = np.empty(len(bases), dtype=np.float64)
    for group in range(3):
        chosen = groups == group
        ratings[chosen] = design(bases[chosen], features[chosen]) @ coefficients[group]
    return np.clip(ratings, 1., 5.)
