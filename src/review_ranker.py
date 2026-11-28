"""Predict ratings with the Vespa review ranking model."""

import hashlib
import json
from pathlib import Path

from vespa import setup
from vespa.corpus import Corpus
from vespa.prepare_embeddings import database_hash
from vespa.retrieval import RETRIEVAL_VERSION, retrieve


class ReviewRanker:
    def __init__(self, database, embeddings, index_dir, container_name):
        index = setup.index_path(Path(index_dir))
        metadata = json.loads((index / 'metadata.json').read_text())
        feed = json.loads((index / 'feed.json').read_text())
        with (Path(embeddings) / 'manifest.json').open('rb') as source:
            embeddings_sha = hashlib.file_digest(source, 'sha256').hexdigest()
        if (not feed['complete'] or feed['database_sha256'] != database_hash(Path(database)) or
                feed['embeddings_sha256'] != embeddings_sha or feed['index_id'] != metadata['id']):
            raise ValueError('The index, database, and embedding cache do not match')
        if not metadata.get('model_sha256'):
            raise ValueError('Deploy a trained LTR model before predicting')
        if metadata.get('model_retrieval_version') != RETRIEVAL_VERSION:
            raise ValueError('The deployed LTR model uses a different candidate retrieval version')
        container = setup.managed_container(container_name)
        labels = container['Config']['Labels']
        if not container['State']['Running'] or labels['competition2.index'] != str(index):
            raise ValueError('The selected container must be running with the selected index')
        self.endpoint = f'http://127.0.0.1:{labels["competition2.query_port"]}'
        self.model_sha256 = metadata['model_sha256']
        self.corpus = Corpus(database, embeddings)
        self.global_hist = self.corpus.user_hist.sum(axis=0)

    def close(self):
        self.corpus.close()


def predict_one(model, user_id, business_id):
    context = model.corpus.query(user_id, business_id)
    hits = retrieve(model.endpoint, context, profile='ltr_predict', hits=50)
    if hits:
        fields = hits[0]['fields']
        return {'user_id': user_id, 'business_id': business_id, 'stars': float(fields['stars']),
                'method': 'ltr', 'review_id_num': fields['review_id_num'], 'candidates': len(hits)}
    if context['target_user_count']:
        stars, method = context['target_user_mean'], 'user_mean'
    elif context['target_business_count']:
        stars, method = context['target_business_mean'], 'business_mean'
    else:
        histogram = model.global_hist.copy()
        for _, rating in model.corpus.pairs.get((context['user'], context['business']), ()):
            histogram[rating - 1] -= 1
        count = int(histogram.sum())
        stars = float(sum((i + 1) * value for i, value in enumerate(histogram)) / count) if count else 3.5
        method = 'global_mean'
    return {'user_id': user_id, 'business_id': business_id, 'stars': stars, 'method': method, 'candidates': 0}
