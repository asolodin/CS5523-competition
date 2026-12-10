from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.exp4.predictors import base_predictions
from src.mlp_prediction import features, predict, target_features
from src.pair_model import PairModel
from src.pair_prediction import predict_pair_ratings
from src.rating_mlp import RatingMLP, load_cache, normalization
from src.review_features import prepare


ROOT = Path(__file__).resolve().parents[1]


class ModelPredictorTests(unittest.TestCase):
    def test_ensemble_uses_experiment_predictors_with_equivalent_results(self):
        scratch = ROOT / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            database = root / 'reviews.sqlite3'
            with closing(sqlite3.connect(database)) as db:
                db.executescript('''CREATE TABLE users(user_id_num INTEGER, user_id TEXT, features BLOB);
                    CREATE TABLE businesses(business_id_num INTEGER, business_id TEXT, attributes BLOB,
                                            categories TEXT, stars REAL);
                    CREATE TABLE attribute_dimensions(position INTEGER, name TEXT);
                    CREATE TABLE train_review(review_id_num INTEGER, user_id_num INTEGER,
                                              business_id_num INTEGER, stars INTEGER, date TEXT);
                    INSERT INTO attribute_dimensions VALUES (0, 'parking');''')
                db.executemany('INSERT INTO users VALUES (?, ?, ?)',
                               [(i, f'u{i}', bytes(48)) for i in range(4)])
                db.executemany('INSERT INTO businesses VALUES (?, ?, ?, ?, ?)',
                               [(i, f'b{i}', bytes([i]), 'Food', 4.0) for i in range(2)])
                reviews = [(2 * i + j, i, j, 1 + 2 * i, '2020-01-01 00:00:00')
                           for i in range(3) for j in range(2)]
                reviews.append((6, 3, 0, 5, '2020-01-02 00:00:00'))
                db.executemany('INSERT INTO train_review VALUES (?, ?, ?, ?, ?)', reviews)
                db.commit()

            full, chronological = root / 'full', root / 'chronological'
            prepare(database, full, full_history=True)
            prepare(database, chronological)
            full_metadata, full_arrays = load_cache(full)
            mean, scale = normalization(full_arrays, full_metadata['training_rows'], include_business_stars=True)
            width = len(mean) + full_arrays['business_vectors'].shape[1]
            mlp = RatingMLP(width)
            exp3_checkpoint = root / 'exp3.pt'
            torch.save({'state_dict': mlp.state_dict(), 'input_width': width, 'metadata': full_metadata,
                        'numeric_mean': mean.tolist(), 'numeric_scale': scale.tolist(),
                        'uses_business_stars': True}, exp3_checkpoint)

            metadata, arrays = load_cache(chronological)
            mean, scale = normalization(arrays, metadata['training_rows'])
            width = len(mean) + arrays['business_vectors'].shape[1]
            pair = PairModel(width, len(arrays['user_vectors']), len(arrays['business_vectors']), vector_width=4)
            exp10_checkpoint = root / 'exp10.pt'
            torch.save({'state_dict': pair.state_dict(), 'input_width': width, 'metadata': metadata,
                        'users': len(arrays['user_vectors']), 'businesses': len(arrays['business_vectors']),
                        'vector_width': 4, 'numeric_mean': mean.tolist(), 'numeric_scale': scale.tolist(),
                        'database_sha256': metadata['database_sha256']}, exp10_checkpoint)

            targets = [{'user_id': 'u3', 'business_id': 'b1'}]
            with patch('src.business_similarity.ROOT', root), patch('torch.cuda.is_available', return_value=False):
                pearson, mlp_ratings, pair_ratings, vectors = base_predictions(
                    database, full, exp3_checkpoint, chronological, exp10_checkpoint, targets, workers=1)
                expected_pair = predict_pair_ratings(database, chronological, exp10_checkpoint, targets, device='cpu')
            expected_vectors = features(full, target_features(database, targets), torch.load(exp3_checkpoint, weights_only=True))
            expected_mlp = predict(mlp, expected_vectors, torch.device('cpu'), 1024)
            self.assertEqual(pearson[0]['stars'], 5.0)
            np.testing.assert_allclose(vectors, expected_vectors)
            np.testing.assert_allclose(mlp_ratings, expected_mlp)
            np.testing.assert_allclose(pair_ratings, expected_pair)


if __name__ == '__main__':
    unittest.main()
