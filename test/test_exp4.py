from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.exp4.run import LATEST_REVIEW_WEIGHT, shortcut_ratings
from experiments.exp4.selector import Selector
from experiments.exp4 import run, train


ROOT = Path(__file__).resolve().parents[1]


class Exp4Tests(unittest.TestCase):
    def test_training_examples_align_labels_with_targets(self):
        directory = ROOT / 'tmp/scratch'
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            targets = Path(temporary) / 'targets.jsonl'
            labels = Path(temporary) / 'labels.jsonl'
            targets.write_text('{"user_id":"u1","business_id":"b"}\n'
                               '{"user_id":"u2","business_id":"b"}\n')
            labels.write_text('{"user_id":"u2","business_id":"b","stars":5}\n'
                              '{"user_id":"u1","business_id":"b","stars":2}\n')
            rows, ratings = train.training_examples(targets, labels)
            self.assertEqual(len(rows), 2)
            np.testing.assert_array_equal(ratings, [2, 5])
            targets.write_text(targets.read_text() + targets.read_text().splitlines()[0] + '\n')
            with self.assertRaisesRegex(ValueError, 'same unique pairs'):
                train.training_examples(targets, labels)

    def test_all_shortcuts_need_no_base_predictions(self):
        self.assertEqual(run.predict_blends(None, None, None, []), {})

    def test_selected_defaults_and_explicit_overrides(self):
        directory = ROOT / 'tmp/scratch'
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            root = Path(temporary)
            (root / 'setup.toml').write_text('''[stores]
database = "tmp/sqlite/current.sqlite3"
review_features = "tmp/data/review-features"
full_history = "tmp/data/full-history"
[split]
path = "tmp/data/current-split"
[selected.exp3]
checkpoint = "tmp/artifacts/exp3.pt"
[selected.exp10]
checkpoint = "tmp/artifacts/exp10.pt"
[selected.exp4]
checkpoint = "tmp/artifacts/selector.json"
[settings.exp4]
workers = 12
epochs = 100
batch_size = 512
learning_rate = 0.001
seed = 42
patience = 8
''')
            with patch.object(run, 'ROOT', root), patch.object(train, 'ROOT', root):
                prediction = run.parse_args([])
                self.assertEqual(prediction.database, root / 'tmp/sqlite/current.sqlite3')
                self.assertEqual(prediction.selector, root / 'tmp/artifacts/selector.json')
                training = train.parse_args([])
                self.assertEqual(training.checkpoint, root / 'tmp/artifacts/exp3.pt')
                self.assertEqual(training.targets, root / 'tmp/data/current-split/holdout_targets.jsonl')
                self.assertEqual(training.learning_rate, .001)
                self.assertEqual(training.batch_size, 512)
                override = run.parse_args(['--database', 'other.sqlite3', '--selector', 'other.json'])
                self.assertEqual(override.database, Path('other.sqlite3'))
                self.assertEqual(override.selector, Path('other.json'))
                override_training = train.parse_args(['--learning-rate', '0.0003', '--batch-size', '256'])
                self.assertEqual(override_training.learning_rate, .0003)
                self.assertEqual(override_training.batch_size, 256)

    def test_selector_returns_convex_weighted_predictions(self):
        model = Selector(feature_width=4, model_count=3)
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        predictions = torch.tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 5.0]])
        ratings, weights = model(torch.ones((2, 4)), predictions)
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
        torch.testing.assert_close(ratings, predictions.mean(dim=1))

    def test_shortcut_weights_last_file_order_review(self):
        directory = ROOT / 'tmp/scratch'
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            database = Path(temporary) / 'reviews.sqlite3'
            with sqlite3.connect(database) as db:
                db.executescript('''CREATE TABLE users(user_id_num INTEGER, user_id TEXT);
                    CREATE TABLE businesses(business_id_num INTEGER, business_id TEXT);
                    CREATE TABLE train_review(review_id_num INTEGER, user_id_num INTEGER,
                        business_id_num INTEGER, stars INTEGER, date TEXT);
                    INSERT INTO users VALUES (0, 'user');
                    INSERT INTO businesses VALUES (0, 'business'), (1, 'single');
                    INSERT INTO train_review VALUES (4, 0, 0, 4, '2024-01-01');
                    INSERT INTO train_review VALUES (5, 0, 0, 5, '2022-01-01');
                    INSERT INTO train_review VALUES (8, 0, 0, 2, '2020-01-01');
                    INSERT INTO train_review VALUES (9, 0, 1, 3, '2020-01-01');''')
            result = shortcut_ratings(database, [('user', 'business'), ('user', 'single'), ('unknown', 'business')])
            self.assertAlmostEqual(result[('user', 'business')], LATEST_REVIEW_WEIGHT * 2 + (1 - LATEST_REVIEW_WEIGHT) * 4.5)
            self.assertEqual(result[('user', 'single')], 3)
            self.assertEqual(len(result), 2)


if __name__ == '__main__':
    unittest.main()
