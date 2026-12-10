"""Predict ratings from a trained user–business pair model."""

import hashlib
import json

import torch

from src.mlp_prediction import features, target_features
from src.pair_model import PairModel


def predict_pair_ratings(database, cache, checkpoint_path, targets, batch_size=1024, device='auto'):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    metadata = json.loads((cache / 'metadata.json').read_text())
    with database.open('rb') as source:
        database_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    if checkpoint['metadata'] != metadata or checkpoint['database_sha256'] != database_hash:
        raise ValueError('Pair model, feature cache, and database do not match')
    examples = target_features(database, targets)
    vectors = features(cache, examples, checkpoint)
    device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else
                          'cpu' if device == 'auto' else device)
    model = PairModel(checkpoint['input_width'], checkpoint['users'], checkpoint['businesses'],
                      checkpoint['vector_width']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            inputs = torch.from_numpy(vectors[start:start + batch_size]).to(device)
            users = torch.tensor([row['user'] for row in batch], dtype=torch.long, device=device)
            businesses = torch.tensor([row['business'] for row in batch], dtype=torch.long, device=device)
            _, ratings = model(inputs, users, businesses)
            predictions.extend(ratings.cpu().tolist())
    return predictions
