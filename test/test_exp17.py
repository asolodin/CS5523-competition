import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from experiments.exp17.model import fit, neighborhood_features, predict
from experiments.exp17.common import ROOT, load_selector


class Exp17Tests(unittest.TestCase):
    def test_weighted_fit_uses_separate_neighbor_groups(self):
        features = np.asarray([[count, 0., 0.] for count in (0, 0, 4, 4, 10, 10)])
        bases = np.ones((6, 1))
        labels = np.asarray([1., 5.] * 3)
        coefficients = fit(bases, features, labels, [3, 3, 1, 1, 2])
        np.testing.assert_allclose(predict(bases, features, coefficients), 2.6, atol=1e-10)

    def test_neighborhood_values_and_clamping(self):
        details = [{'neighbor_count': 2, 'mean_co_rater_count': 9, 'weighted_rating_std': .5}]
        features = neighborhood_features(details)
        np.testing.assert_allclose(features, [[2, np.log(10), .5]])
        coefficients = np.zeros((3, 5))
        coefficients[:, 0] = 9
        np.testing.assert_allclose(predict(np.ones((1, 1)), features, coefficients), [5])

    def test_selector_rejects_changed_inputs(self):
        scratch = ROOT / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            path = Path(directory) / 'selector.json'
            path.write_text(json.dumps({'inputs': {'database': 'tmp/sqlite/example.sqlite3'},
                                        'models': ['exp1'], 'fingerprints': {'pearson_cache': 'original'}}))
            with patch('experiments.exp17.common.prepare_cache'), \
                 patch('experiments.exp17.common.input_fingerprints', return_value={'pearson_cache': 'changed'}):
                with self.assertRaisesRegex(ValueError, 'inputs differ'):
                    load_selector(path)


if __name__ == '__main__':
    unittest.main()
