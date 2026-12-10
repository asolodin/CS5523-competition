"""Build base predictions and neighborhood details for rating selectors."""

import hashlib
import json

import numpy as np
import torch

from src.mlp_prediction import features, predict, target_features
from src.pair_prediction import predict_pair_ratings
from src.pearson_predictor import Exp1, predict_one
from src.rating_mlp import RatingMLP
from src.review_pair_predictor import predict_review_ratings


def predict_bases(paths, targets, models, workers=12, min_common=3, max_neighbors=10, device='auto'):
    """Return base ratings and the EXP1 neighborhood for each target."""
    database = paths['database']
    with Exp1(database, workers=workers, min_common=min_common, max_neighbors=max_neighbors) as model:
        pearson = [predict_one(model, row['user_id'], row['business_id']) for row in targets]
    checkpoint = torch.load(paths['exp3_checkpoint'], map_location='cpu', weights_only=True)
    metadata = json.loads((paths['full_history'] / 'metadata.json').read_text())
    with database.open('rb') as source:
        database_sha = hashlib.file_digest(source, 'sha256').hexdigest()
    if metadata != checkpoint['metadata'] or metadata['database_sha256'] != database_sha:
        raise ValueError('EXP3 checkpoint, features and database do not match')
    selected_device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else
                                   'cpu' if device == 'auto' else device)
    network = RatingMLP(checkpoint['input_width']).to(selected_device)
    network.load_state_dict(checkpoint['state_dict'])
    x = features(paths['full_history'], target_features(database, targets), checkpoint)
    predictions = {
        'exp1': [row['stars'] for row in pearson],
        'exp3': predict(network, x, selected_device, 1024),
        'exp10': predict_pair_ratings(database, paths['review_features'], paths['exp10_checkpoint'],
                                      targets, device=device),
    }
    if 'exp16' in models:
        predictions['exp16'] = predict_review_ratings(database, targets, paths['embeddings'],
                                                       paths['clusters'], paths['distances'], device=device)
    return pearson, np.column_stack([predictions[name] for name in models])
