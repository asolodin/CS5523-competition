"""Load EXP10 and predict ratings for user–business pairs."""

import hashlib
import json

import torch
from torch.nn import functional as F

from src.mlp_prediction import features, target_features
from src.pair_model import PairModel


def cluster_prediction(vectors, centers, ratings, neighbors):
    distances = torch.cdist(F.normalize(vectors, dim=1).double(), centers.double())
    nearest, indices = distances.topk(neighbors, dim=1, largest=False)
    values = ratings[indices].to(distances.dtype)
    if neighbors == 1:
        return values[:, 0]
    total = nearest.sum(dim=1)
    weight = torch.where(total == 0, 0.5, nearest[:, 0] / total.clamp_min(torch.finfo(total.dtype).tiny))
    return values[:, 0] + weight * (values[:, 1] - values[:, 0])


class Predictor:
    def __init__(self, database, cache, checkpoint_path, device='auto'):
        self.database = database
        self.cache = cache
        self.checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        metadata = json.loads((cache / 'metadata.json').read_text())
        with database.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if self.checkpoint['metadata'] != metadata or self.checkpoint['database_sha256'] != digest:
            raise ValueError('Pair model, feature cache, and database do not match')
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else
                                   'cpu' if device == 'auto' else device)
        self.model = PairModel(self.checkpoint['input_width'], self.checkpoint['users'],
                               self.checkpoint['businesses'], self.checkpoint['vector_width']).to(self.device)
        self.model.load_state_dict(self.checkpoint['state_dict'])
        self.model.eval()

    def predict(self, targets, batch_size=1024, centers=None, ratings=None, neighbors=2):
        examples = target_features(self.database, targets)
        vectors = features(self.cache, examples, self.checkpoint)
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(examples), batch_size):
                batch = examples[start:start + batch_size]
                inputs = torch.from_numpy(vectors[start:start + batch_size]).to(self.device)
                users = torch.tensor([row['user'] for row in batch], dtype=torch.long, device=self.device)
                businesses = torch.tensor([row['business'] for row in batch], dtype=torch.long, device=self.device)
                pairs, scores = self.model(inputs, users, businesses)
                if centers is not None:
                    scores = cluster_prediction(pairs, centers, ratings, neighbors)
                predictions.extend(scores.cpu().tolist())
        return predictions
