"""Base predictions for the EXP4 blend."""

import hashlib
import json
from pathlib import Path

import torch

from src.mlp_prediction import features, predict, target_features
from src.pearson_predictor import Exp1, predict_one
from src.rating_mlp import RatingMLP


def base_predictions(database, cache, checkpoint_path, targets, workers=12, batch_size=1024):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    metadata = json.loads((cache / 'metadata.json').read_text())
    if checkpoint['metadata'] != metadata:
        raise ValueError('MLP checkpoint and feature cache do not match')
    with database.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != metadata['database_sha256']:
        raise ValueError('database differs from the MLP training data')

    with Exp1(database, workers=workers) as model:
        pearson = [predict_one(model, row['user_id'], row['business_id']) for row in targets]

    examples = target_features(database, targets)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RatingMLP(checkpoint['input_width']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    mlp = predict(model, features(cache, examples, checkpoint), device, batch_size)
    return pearson, mlp


def latest_mlp_checkpoint(root):
    checkpoints = sorted((root / 'tmp/artifacts/exp3/full').glob('run-*/model.pt'))
    if not checkpoints:
        raise FileNotFoundError('EXP3 checkpoint is missing')
    return checkpoints[-1]


def latest_pair_checkpoint(root):
    checkpoints = sorted((root / 'tmp/artifacts/exp10').glob('run-*/model.pt'))
    if not checkpoints:
        raise FileNotFoundError('EXP10 checkpoint is missing')
    return checkpoints[-1]
