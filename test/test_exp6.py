from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.exp6.train import collect_group
from src.review_ranker import predict_one
from vespa.corpus import Corpus
from vespa.feed_reviews import document
from vespa.prepare_embeddings import database_hash, save_manifest
from vespa.retrieval import FEATURES, query_body


ROOT = Path(__file__).resolve().parents[1]


class ReviewRankingTest(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        database = directory / 'training.sqlite3'
        db = sqlite3.connect(database)
        db.execute('CREATE TABLE users (user_id TEXT, user_id_num INT, friend_count INT)')
        db.execute('CREATE TABLE businesses (business_id TEXT, business_id_num INT, name TEXT, categories TEXT, attributes BLOB, stars REAL)')
        db.execute('CREATE TABLE train_review (review_id_num INT, user_id_num INT, business_id_num INT, stars INT, votes BLOB, vote_overflow TEXT, text TEXT, date TEXT, is_open INT)')
        db.executemany('INSERT INTO users VALUES (?, ?, ?)', [('u0', 0, 2), ('u1', 1, 3)])
        attributes = bytes([128] * 81)
        db.executemany('INSERT INTO businesses VALUES (?, ?, ?, ?, ?, ?)',
                       [('b0', 0, 'A', 'Food', attributes, 4.0), ('b1', 1, 'B', 'Food', attributes, 3.5)])
        reviews = [(0, 0, 0, 1, bytes([128, 2, 3]), '{"useful":200}', 'first', '2020-01-01', 1),
                   (1, 0, 0, 5, bytes(3), None, 'second', '2020-01-02', 1),
                   (2, 0, 1, 4, bytes(3), None, 'third', '2020-01-03', 1),
                   (3, 1, 0, 3, bytes(3), None, 'fourth', '2020-01-04', 1)]
        db.executemany('INSERT INTO train_review VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', reviews)
        db.commit()
        db.close()
        embeddings = directory / 'embeddings'
        embeddings.mkdir()
        vectors = np.zeros((4, 384), dtype=np.float32)
        for i in range(4):
            vectors[i, i] = 1
        np.save(embeddings / 'reviews.npy', vectors)
        np.save(embeddings / 'categories.npy', np.zeros((2, 384), dtype=np.float32))
        np.save(embeddings / 'user_sums.npy', np.array([vectors[0] + vectors[1] + vectors[2], vectors[3]]))
        save_manifest(embeddings / 'manifest.json', {'complete': True, 'database_sha256': database_hash(database),
                                                    'user_count': 2, 'business_count': 2})
        self.corpus = Corpus(database, embeddings)
        self.addCleanup(self.corpus.close)

    def test_query_excludes_every_review_of_target_pair(self):
        query = self.corpus.query('u0', 'b0')
        self.assertEqual(query['user_hist'], [0, 0, 0, 1, 0])
        self.assertEqual(query['business_hist'], [0, 0, 1, 0, 0])
        self.assertEqual(query['target_user_mean'], 4)
        self.assertEqual(query['target_business_mean'], 3)
        self.assertEqual(query['user_embedding'][:4], [0, 0, 1, 0])
        body = query_body(query)
        self.assertIn('and !(user_id_num = 0 and business_id_num = 0)', body['yql'])

    def test_text_query_does_not_treat_business_punctuation_as_query_syntax(self):
        query = self.corpus.query('u0', 'b0')
        query['name'] = 'Alice ("Cafe" OR Bar)'
        body = query_body(query)
        self.assertEqual(body['business_name'], 'alice cafe or bar')

    def test_feed_preserves_overflow_votes(self):
        row = self.corpus.connection.execute('SELECT * FROM train_review WHERE review_id_num = 0').fetchone()
        fields = document(self.corpus, row, {0: 2, 1: 3})
        self.assertEqual((fields['useful'], fields['funny'], fields['cool']), (200, 2, 3))
        self.assertEqual(fields['reviewer_hist']['values'], [1, 0, 0, 1, 1])

    @patch('experiments.exp6.train.retrieve')
    def test_repeated_reviews_create_distinct_training_groups(self, retrieve):
        retrieve.return_value = [
            {'fields': {'stars': 1, 'matchfeatures': {name: 0 for name in FEATURES}}},
            {'fields': {'stars': 5, 'matchfeatures': {name: 0 for name in FEATURES}}},
        ]
        groups = collect_group(self.corpus, 'http://example', (0, 0))
        self.assertEqual([group[1].tolist() for group in groups], [[4, 0], [0, 4]])

    @patch('src.review_ranker.retrieve', return_value=[])
    def test_no_candidates_uses_user_mean(self, retrieve):
        model = SimpleNamespace(corpus=self.corpus, endpoint='http://example',
                                global_hist=self.corpus.user_hist.sum(axis=0))
        result = predict_one(model, 'u0', 'b0')
        self.assertEqual(result['method'], 'user_mean')
        self.assertEqual(result['stars'], 4)


if __name__ == '__main__':
    unittest.main()
