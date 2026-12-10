import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from experiments.exp8.run import ClusterRatings
from experiments.exp8.train import cluster
import torch


class Exp8Test(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.database = directory / 'example.sqlite3'
        with sqlite3.connect(self.database) as db:
            db.executescript('''
                CREATE TABLE users (user_id TEXT, user_id_num INTEGER);
                CREATE TABLE businesses (business_id TEXT, business_id_num INTEGER);
                CREATE TABLE train_review (review_id_num INTEGER, user_id_num INTEGER, business_id_num INTEGER, stars INTEGER);
                INSERT INTO users VALUES ('u0',0), ('u1',1), ('u2',2);
                INSERT INTO businesses VALUES ('b0',0), ('b1',1), ('b2',2);
                INSERT INTO train_review VALUES (0,0,0,1), (1,1,0,3), (2,0,0,5),
                    (3,1,2,2), (4,1,1,2), (5,2,1,4);
            ''')
        with self.database.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        clusters = directory / 'clusters.npz'
        np.savez(clusters, user_clusters=[0, 0, 1], business_clusters=[0, 1, 0],
                 user_centers=np.zeros((2, 2)), business_centers=np.zeros((2, 2)), database_sha256=digest)
        self.model = ClusterRatings(self.database, clusters)

    def test_blend_uses_latest_review_and_excludes_target_when_requested(self):
        row = self.model.predict('u0', 'b0')
        self.assertEqual(row['specific_count'], 2)
        self.assertEqual(row['specific_average'], 4)
        self.assertAlmostEqual(row['stars'], (2 * 4 + 10 * (10 / 3)) / 12)
        row = self.model.predict('u0', 'b0', exclude_pair=True)
        self.assertEqual(row['specific_count'], 1)
        self.assertAlmostEqual(row['stars'], (3 + 10 * 2.5) / 11)

    def test_fallback_means(self):
        self.assertEqual(self.model.predict('u2', 'b0')['stars'], 4)
        self.assertEqual(self.model.predict('missing', 'b0')['stars'], 4)
        self.assertAlmostEqual(self.model.predict('missing', 'missing')['stars'], 3.2)

    def test_cpu_clustering(self):
        rng = np.random.default_rng(42)
        vectors = np.concatenate([rng.normal(0, 0.1, (100, 3)), rng.normal(5, 0.1, (100, 3))]).astype(np.float32)
        centers, assignments = cluster(vectors, 2, 2, 42, torch.device('cpu'))
        self.assertEqual(centers.shape, (2, 3))
        self.assertEqual(len(set(assignments[:100])), 1)
        self.assertEqual(len(set(assignments[100:])), 1)
        self.assertNotEqual(assignments[0], assignments[-1])


if __name__ == '__main__':
    unittest.main()
