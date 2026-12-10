from contextlib import closing
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
from experiments.exp1.build_similarity import Pearson, prepare_ratings
from experiments.exp1.run import predict_one


class Exp1Tests(unittest.TestCase):
    def test_latest_review_and_undefined_correlation(self):
        with closing(sqlite3.connect(':memory:')) as source, closing(sqlite3.connect(':memory:')) as cache:
            source.execute('''CREATE TABLE train_review (
                review_id_num INTEGER, user_id_num INTEGER, business_id_num INTEGER, stars INTEGER, date TEXT)''')
            source.executemany('INSERT INTO train_review VALUES (?,?,?,?,?)', [
                (1, 0, 0, 1, '2021-01-01'), (2, 0, 0, 5, '2020-01-01'),
                (3, 0, 1, 3, '2022-01-01')])
            prepare_ratings(source, cache)
            self.assertEqual(cache.execute('SELECT rating FROM ratings WHERE user_id_num=0 AND business_id_num=0').fetchone()[0], 1)
        constant = Pearson()
        for x, y in [(1, 2), (1, 3), (1, 4)]:
            constant.step(x, y)
        self.assertIsNone(constant.finalize())

    def test_prediction_and_selector_metadata(self):
        with closing(sqlite3.connect(':memory:')) as db:
            db.executescript('''CREATE TABLE ratings(user_id_num INTEGER, business_id_num INTEGER, rating REAL);
                CREATE TABLE similarity(b1 INTEGER, b2 INTEGER, correlation REAL, co_rater_count INTEGER);
                INSERT INTO ratings VALUES (0, 1, 4), (0, 2, 2), (0, 0, 5), (1, 0, 1);
                INSERT INTO similarity VALUES (0, 1, 0.8, 3), (0, 2, 0.6, 4);''')
            model = SimpleNamespace(cache=db, users={'u': 0}, businesses={'target': 0},
                                    min_common=3, max_neighbors=2, global_mean=3)
            result = predict_one(model, 'u', 'target')
            self.assertEqual((result['stars'], result['method'], result['neighbor_count'], result['eligible_neighbors']),
                             (3.1, 'pearson', 2, 2))
            self.assertEqual(result['mean_co_rater_count'], 3.5)
            mean = (0.8 * 4 + 0.6 * 2) / 1.4
            expected_std = math.sqrt((0.8 * (4 - mean) ** 2 + 0.6 * (2 - mean) ** 2) / 1.4)
            self.assertAlmostEqual(result['weighted_rating_std'], expected_std)
            model.max_neighbors = 1
            result = predict_one(model, 'u', 'target')
            self.assertEqual((result['stars'], result['neighbor_count'], result['eligible_neighbors']), (4, 1, 2))
            model.min_common = 5
            result = predict_one(model, 'u', 'target')
            self.assertEqual((result['stars'], result['method'], result['neighbor_count']), (3.7, 'user_mean', 0))
            self.assertEqual(predict_one(model, 'new', 'target')['stars'], 3)
            self.assertEqual(predict_one(model, 'new', 'missing')['method'], 'global_mean')


if __name__ == '__main__':
    unittest.main()
