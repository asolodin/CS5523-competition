import importlib.util
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('exp0', ROOT / 'experiments/exp0/run.py')
exp0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp0)


class BaselineTests(unittest.TestCase):
    def test_cli_can_run_twice_without_overwriting_results(self):
        data_dir = ROOT / 'tmp/evaluation'
        sqlite_dir = ROOT / 'tmp/sqlite'
        data_dir.mkdir(parents=True, exist_ok=True)
        sqlite_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=data_dir) as data, tempfile.TemporaryDirectory(dir=sqlite_dir) as temp_db:
            data = Path(data)
            database = Path(temp_db) / 'reviews.sqlite3'
            with sqlite3.connect(database) as db:
                db.executescript('''CREATE TABLE users(user_id_num INTEGER, user_id TEXT);
                    CREATE TABLE businesses(business_id_num INTEGER, business_id TEXT, stars REAL);
                    CREATE TABLE train_review(user_id_num INTEGER, business_id_num INTEGER, stars INTEGER);
                    INSERT INTO users VALUES (0, 'u');
                    INSERT INTO businesses VALUES (0, 'b', 4);
                    INSERT INTO train_review VALUES (0, 0, 4);''')
            db.close()
            targets = data / 'targets.jsonl'
            targets.write_text(json.dumps({'user_id': 'u', 'business_id': 'b'}) + '\n')
            parent = data / 'outputs'
            parent.mkdir()
            (parent / 'existing.txt').write_text('keep')
            command = [sys.executable, str(ROOT / 'experiments/exp0/run.py'), '--database', str(database),
                       '--targets', str(targets), '--no-labels', '--output', str(parent)]
            environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
            runs = [json.loads(subprocess.run(command, check=True, capture_output=True, text=True,
                                             env=environment).stdout) for _ in range(2)]
            self.assertNotEqual(runs[0]['output'], runs[1]['output'])
            for run in runs:
                predictions = Path(run['output']) / 'predictions.jsonl'
                self.assertEqual(json.loads(predictions.read_text())['stars'], 4)
            self.assertEqual((parent / 'existing.txt').read_text(), 'keep')
            recorded = data / 'experiments/exp0/results'
            (data / 'setup.toml').write_text('[stores]\ndatabase = "tmp/sqlite/reviews.sqlite3"\n')
            arguments = ['run.py', '--database', str(database), '--targets', str(targets),
                         '--no-labels', '--output', str(recorded)]
            output = io.StringIO()
            with patch.object(exp0, 'ROOT', data), patch.object(sys, 'argv', arguments), redirect_stdout(output):
                exp0.main()
            recorded_run = Path(json.loads(output.getvalue())['output'])
            self.assertEqual(recorded_run.parent, recorded)
            self.assertTrue((recorded_run / 'results.json').is_file())
            evaluation = data / 'tmp/evaluation/exp0'
            arguments[-1] = str(evaluation)
            output = io.StringIO()
            with patch.object(exp0, 'ROOT', data), patch.object(sys, 'argv', arguments), redirect_stdout(output):
                exp0.main()
            self.assertEqual(Path(json.loads(output.getvalue())['output']).parent, evaluation)

    def test_training_means_and_fallbacks(self):
        directory = ROOT / 'tmp/sqlite'
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            database = Path(temporary) / 'reviews.sqlite3'
            with sqlite3.connect(database) as db:
                db.executescript('''CREATE TABLE users(user_id_num INTEGER, user_id TEXT);
                    CREATE TABLE businesses(business_id_num INTEGER, business_id TEXT, stars REAL);
                    CREATE TABLE train_review(user_id_num INTEGER, business_id_num INTEGER, stars INTEGER);
                    INSERT INTO users VALUES (0, 'u'), (1, 'v');
                    INSERT INTO businesses VALUES (0, 'b', 4.5), (1, 'c', NULL);
                    INSERT INTO train_review VALUES (0, 0, 1), (0, 0, 5), (0, 1, 5), (1, 0, 4);''')
            db.close()
            means = exp0.training_means(database)
            targets = [{'user_id': 'u', 'business_id': 'b'},
                       {'user_id': 'new', 'business_id': 'b'},
                       {'user_id': 'new', 'business_id': 'c'},
                       {'user_id': 'u', 'business_id': 'missing'},
                       {'user_id': 'new', 'business_id': 'new'}]
            rows = exp0.predict(targets, *means)
            self.assertEqual([row['method'] for row in rows],
                             ['blend', 'business_stars', 'business_mean', 'user_mean', 'global_mean'])
            self.assertAlmostEqual(rows[0]['stars'], 0.75 * (11 / 3) + 0.25 * 4.5)
            self.assertAlmostEqual(rows[1]['stars'], 4.5)
            self.assertAlmostEqual(rows[2]['stars'], 5)
            self.assertAlmostEqual(rows[3]['stars'], 11 / 3)
            self.assertAlmostEqual(rows[4]['stars'], 15 / 4)

    def test_evaluation_matches_pairs_and_computes_rmse(self):
        predictions = [{'user_id': 'u', 'business_id': 'a', 'stars': 3},
                       {'user_id': 'u', 'business_id': 'b', 'stars': 4}]
        labels = [{'user_id': 'u', 'business_id': 'b', 'stars': 3},
                  {'user_id': 'u', 'business_id': 'a', 'stars': 1}]
        metrics = exp0.evaluate(predictions, labels)
        self.assertAlmostEqual(metrics['rmse'], math.sqrt(2.5))
        self.assertEqual(metrics['rmse_125'], 2)
        with self.assertRaises(ValueError):
            exp0.evaluate(predictions, labels[:1])


if __name__ == '__main__':
    unittest.main()
