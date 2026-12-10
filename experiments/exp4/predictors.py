"""Collect the base-model predictions and selector features for EXP4."""

from experiments.exp1.predictor import predict_targets
from experiments.exp3.predictor import Predictor as Exp3
from experiments.exp10.predictor import Predictor as Exp10


def base_predictions(database, exp3_cache, exp3_checkpoint, exp10_cache, exp10_checkpoint, targets, workers=12):
    # EXP1 returns neighborhood details as well as each rating.
    pearson = predict_targets(database, targets, workers)
    exp3 = Exp3(database, exp3_cache, exp3_checkpoint)
    # Reuse EXP3's user–business vectors as input to the selector.
    vectors = exp3.features(targets)
    mlp = exp3.predict(vectors)
    # EXP10 constructs its own features because its checkpoint uses a different feature cache.
    exp10 = Exp10(database, exp10_cache, exp10_checkpoint)
    pair = exp10.predict(targets)
    return pearson, mlp, pair, vectors
