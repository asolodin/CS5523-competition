"""Load EXP3 and construct its feature vectors and predictions."""

import hashlib
import json

import torch

from src.mlp_prediction import features, predict, target_features
from src.rating_mlp import RatingMLP


class Predictor:
    def __init__(self, database, cache, checkpoint_path, device='auto'):
        self.database = database
        self.cache = cache
        self.checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        metadata = json.loads((cache / 'metadata.json').read_text())
        if self.checkpoint['metadata'] != metadata:
            raise ValueError('MLP checkpoint and feature cache do not match')
        with database.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if digest != metadata['database_sha256']:
            raise ValueError('database differs from the MLP training data')
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else
                                   'cpu' if device == 'auto' else device)
        self.model = RatingMLP(self.checkpoint['input_width']).to(self.device)
        self.model.load_state_dict(self.checkpoint['state_dict'])

    def features(self, targets):
        return features(self.cache, target_features(self.database, targets), self.checkpoint)

    def predict(self, vectors, batch_size=1024):
        return predict(self.model, vectors, self.device, batch_size)
