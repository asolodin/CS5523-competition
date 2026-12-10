import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import lightgbm as lgb
import numpy as np

from experiments.exp15.features import FEATURE_NAMES, pool_features
from experiments.exp15.train import fit


ROOT = Path(__file__).resolve().parents[1]


def example(i):
    rating = 5 if i % 2 else 1
    source = {'review_id_num': i, 'stars': rating}
    return {'user_id': f'u{i}', 'business_id': f'b{i}', 'baseline': 3.0, 'stars': 3.0,
            'actual_stars': rating, 'pool_rating': float(rating), 'confidence': .3,
            'history_count': 1, 'selected_cluster': 0,
            'attempts': [{'cluster': 0, 'rank': 0, 'sources': [source]}],
            'pool': [{'stars': rating, 'paths': [{'source_review_id': i, 'first_score': .9,
                                                 'second_score': None}]}]}


class Exp15TrainingTests(unittest.TestCase):
    def test_features_ignore_label_and_preserve_heuristic_for_inference(self):
        case = example(0)
        features = pool_features(case)
        self.assertEqual(len(features), len(FEATURE_NAMES))
        case['actual_stars'] = 5
        self.assertEqual(features, pool_features(case))
        case['heuristic_stars'], case['stars'] = case['stars'], 4.2
        self.assertEqual(features, pool_features(case))

    def test_fit_learns_correction_from_training_pools(self):
        directory = ROOT / 'tmp/scratch'
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            root = Path(temp)
            cases = [example(i) for i in range(600)]
            pools, targets = root / 'pools.jsonl', root / 'targets.jsonl'
            pools.write_text(''.join(json.dumps(row) + '\n' for row in cases))
            targets.write_text(''.join(json.dumps({'user_id': row['user_id'], 'business_id': row['business_id']}) + '\n'
                                       for row in cases))
            args = SimpleNamespace(targets=targets, seed=42, threads=1, output=root / 'models',
                                   num_leaves=31, min_child_samples=100)
            output = fit([pools], args, root / 'work')
            model = lgb.Booster(model_file=str(output / 'model.txt'))
            x = np.asarray([pool_features(row) for row in cases], dtype=np.float32)
            predictions = 3 + model.predict(x, num_threads=1)
            labels = np.asarray([row['actual_stars'] for row in cases])
            self.assertLess(np.sqrt(np.mean((predictions - labels) ** 2)), .5)
            self.assertEqual(model.feature_name(), list(FEATURE_NAMES))


if __name__ == '__main__':
    unittest.main()
