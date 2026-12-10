import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from experiments.exp3.prepare import History, prepare
from experiments.exp3.train import cache_batch, load_cache


class Exp3Tests(unittest.TestCase):
    def test_selected_paths_and_cli_overrides(self):
        from experiments.exp3 import run

        scratch = ROOT / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            (root / 'setup.toml').write_text('''[stores]
database = "tmp/sqlite/new.sqlite3"
full_history = "tmp/data/new-features"
[selected.exp3]
checkpoint = "tmp/artifacts/new.pt"
''')
            with patch.object(run, 'ROOT', root):
                defaults = run.parse_args([])
                self.assertEqual(defaults.database, root / 'tmp/sqlite/new.sqlite3')
                self.assertEqual(defaults.data, root / 'tmp/data/new-features')
                self.assertEqual(defaults.checkpoint, root / 'tmp/artifacts/new.pt')
                overrides = run.parse_args(['--database', 'other.sqlite3', '--data', 'other-data',
                                            '--checkpoint', 'other.pt', '--no-labels'])
                self.assertEqual(overrides.database, Path('other.sqlite3'))
                self.assertEqual(overrides.data, Path('other-data'))
                self.assertEqual(overrides.checkpoint, Path('other.pt'))
                self.assertIsNone(overrides.labels)

    def test_history_excludes_all_reviews_of_target_pair(self):
        history = History()
        history.update(1, 1)
        history.update(2, 4)
        history.update(1, 5)
        result = history.features(1)
        self.assertEqual(result[0:3], (1, 4.0, 0.0))
        self.assertEqual(result[8:11], (1, 4.0, 0.0))

    def test_history_preparation_and_cpu_training(self):
        scratch = ROOT / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            database = root / 'reviews.sqlite3'
            with sqlite3.connect(database) as db:
                db.executescript('''CREATE TABLE users(user_id_num INTEGER, features BLOB);
                    CREATE TABLE businesses(business_id_num INTEGER, attributes BLOB, categories TEXT, stars REAL);
                    CREATE TABLE attribute_dimensions(position INTEGER, name TEXT);
                    CREATE TABLE train_review(review_id_num INTEGER, user_id_num INTEGER,
                        business_id_num INTEGER, stars INTEGER, date TEXT);
                    INSERT INTO attribute_dimensions VALUES (0, 'parking');''')
                db.executemany('INSERT INTO users VALUES (?, ?)', [(i, bytes(48)) for i in range(2)])
                db.executemany('INSERT INTO businesses VALUES (?, ?, ?, ?)',
                               [(i, bytes([i % 2]), 'Food', None if i == 0 else 4.5) for i in range(20)])
                rows = [(i, i % 2, i, 1 + i % 5, '2020-01-01 00:00:00') for i in range(20)]
                rows.append((20, 0, 0, 5, '2020-01-02 00:00:00'))
                db.executemany('INSERT INTO train_review VALUES (?, ?, ?, ?, ?)', rows)
            cache = root / 'cache'
            metadata = prepare(database, cache)
            self.assertEqual(metadata['training_rows'], 21)
            _, arrays = load_cache(cache)
            np.testing.assert_array_equal(arrays['business_stars'][0], [0, 1])
            np.testing.assert_array_equal(arrays['business_stars'][1], [4.5, 0])
            self.assertEqual(metadata['history_scope'], 'full_training_excluding_target_pair')
            expected_counts = [9 + int(i > 0 and i % 2 == 0) for i in range(20)]
            np.testing.assert_array_equal(arrays['user_history'][:20, 0], expected_counts)
            self.assertEqual(arrays['user_history'][20, 0], 9)
            count = len(metadata['user_features']) + 26
            inputs = cache_batch(arrays, np.array([0]), np.zeros(count), np.ones(count), include_business_stars=True)
            self.assertEqual(inputs.shape[1], count + arrays['business_vectors'].shape[1])
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
            command = [sys.executable, str(ROOT / 'experiments/exp3/train.py'), '--data', str(cache),
                       '--output', str(root / 'models'), '--epochs', '1', '--batch-size', '16']
            completed = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            self.assertIn('on cpu', completed.stdout)
            self.assertEqual(len(list((root / 'models/full').glob('run-*/model.pt'))), 1)


if __name__ == '__main__':
    unittest.main()
