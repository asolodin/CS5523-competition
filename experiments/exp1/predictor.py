"""Initialize EXP1 and predict ratings for a collection of pairs."""

from src.pearson_predictor import Exp1, predict_one


def predict_targets(database, targets, workers=12, min_common=3, max_neighbors=10):
    with Exp1(database, workers, min_common, max_neighbors) as model:
        return [predict_one(model, row['user_id'], row['business_id']) for row in targets]
