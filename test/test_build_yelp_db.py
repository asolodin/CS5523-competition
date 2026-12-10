import json
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
from src.build_yelp_db import COMPLIMENTS, create_database


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


class DatabaseBuildTests(unittest.TestCase):
    def test_schema_and_training_reviews(self):
        data_dir = ROOT / 'tmp/data'
        sqlite_dir = ROOT / 'tmp/sqlite'
        data_dir.mkdir(parents=True, exist_ok=True)
        sqlite_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=data_dir) as data, tempfile.TemporaryDirectory(dir=sqlite_dir) as output:
            data = Path(data)
            destination = Path(output) / 'nested/yelp.sqlite3'
            business = {'business_id': 'b', 'name': 'Shop', 'is_open': 1,
                        'attributes': {'BikeParking': 'True', 'BusinessParking': "{'street': False}"},
                        'hours': {'Monday': '9:00-17:30'}}
            user = {'user_id': 'u', 'friends': 'v, missing', 'yelping_since': '2010-01-02 03:04:05',
                    'review_count': 1, 'useful': 0, 'funny': 0, 'cool': 0, 'fans': 0, 'average_stars': 4.0,
                    **{name: 0 for name in COMPLIMENTS}}
            other = {**user, 'user_id': 'v', 'friends': 'None'}
            review = {'review_id': 'r', 'user_id': 'u', 'business_id': 'b', 'stars': 4.0,
                      'useful': 2, 'funny': 127, 'cool': 130, 'text': 'Good', 'date': '2020-01-01 00:00:00'}
            for name, rows in [('business.json', [business]), ('user.json', [user, other]),
                               ('reviews.jsonl', [review])]:
                write_jsonl(data / name, rows)
            result = create_database(data / 'business.json', data / 'user.json', data / 'reviews.jsonl', destination)
            self.assertEqual(result, (1, 2, 2, 1, 1, 1, 1))
            with sqlite3.connect(destination) as db:
                self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(), [])
                self.assertEqual(db.execute('SELECT user_id_num, friend_id_num FROM user_friends').fetchall(), [(0, 1)])
                self.assertEqual(db.execute('SELECT friend_count, length(features) FROM users WHERE user_id_num=0').fetchone(), (2, 48))
                stars, votes, overflow, is_open = db.execute('SELECT stars, votes, vote_overflow, is_open FROM train_review').fetchone()
                self.assertEqual((stars, struct.unpack('3b', votes), json.loads(overflow), is_open), (4, (2, 127, -128), {'cool': 130}, 1))
                db.execute('UPDATE businesses SET is_open=0')
                self.assertEqual(db.execute('SELECT is_open FROM train_review').fetchone()[0], 0)
            with self.assertRaises(FileExistsError):
                create_database(data / 'business.json', data / 'user.json', data / 'reviews.jsonl', destination)


if __name__ == '__main__':
    unittest.main()
