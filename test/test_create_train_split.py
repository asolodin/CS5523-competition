import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
from src.create_train_split import rating_quotas, read_pairs, select_holdout, write_split


class TrainSplitTests(unittest.TestCase):
    def test_quotas_are_exact_and_deterministic(self):
        self.assertEqual(rating_quotas(32360, [5, 5, 10, 50, 30]), [1618, 1618, 3236, 16180, 9708])
        self.assertEqual(sum(rating_quotas(7, [1, 1, 1, 1, 1])), 7)

    def test_split_keeps_pairs_together_and_uses_last_rating(self):
        temporary_root = ROOT / 'tmp/data'
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            path = Path(directory) / 'reviews.jsonl'
            rows = [{'user_id': f'u{user}', 'business_id': f'b{business}',
                     'stars': (user + business) % 5 + 1}
                    for user in range(5) for business in range(5)]
            rows.append({**rows[0], 'stars': 5})
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            pairs, digest = read_pairs(path)
            self.assertEqual(pairs['u0', 'b0'], 5)
            holdout, quotas = select_holdout(pairs, 5, [1, 1, 1, 1, 1], 42)
            self.assertEqual((holdout, quotas), select_holdout(pairs, 5, [1, 1, 1, 1, 1], 42))
            output = Path(directory) / 'nested' / 'split'
            manifest = write_split(path, output, pairs, holdout, digest, 0.2, [1] * 5, 42, quotas)
            def read(name):
                return [json.loads(line) for line in (output / name).read_text().splitlines()]
            train = read('train_review.jsonl')
            heldout = read('holdout_review.jsonl')
            labels = read('holdout_ratings.jsonl')
            self.assertEqual(len(train) + len(heldout), len(rows))
            self.assertEqual({(r['user_id'], r['business_id']) for r in heldout}, holdout)
            self.assertFalse({(r['user_id'], r['business_id']) for r in train} & holdout)
            self.assertEqual({r['user_id'] for r in train}, {r['user_id'] for r in rows})
            self.assertEqual({r['business_id'] for r in train}, {r['business_id'] for r in rows})
            self.assertEqual({(r['user_id'], r['business_id']): r['stars'] for r in labels},
                             {pair: pairs[pair] for pair in holdout})
            self.assertEqual(manifest['holdout_pairs'], 5)

    def test_impossible_coverage_fails(self):
        with self.assertRaises(ValueError):
            select_holdout({('u', 'b'): 1}, 1, [1, 0, 0, 0, 0], 42)


if __name__ == '__main__':
    unittest.main()
