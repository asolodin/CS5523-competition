import unittest

import numpy as np
import torch

from experiments.exp10.cluster import latest_rows, select_elbow
from experiments.exp10.model import PairModel, ordinal_loss
from experiments.exp10.run import cluster_prediction


class Exp10Test(unittest.TestCase):
    def test_duplicate_pairs_keep_last_review_id(self):
        users = np.array([0, 1, 0, 0])
        businesses = np.array([2, 2, 2, 3])
        reviews = np.array([12, 2, 8, 9])
        np.testing.assert_array_equal(latest_rows(users, businesses, reviews), [0, 1, 3])

    def test_linear_elbow_and_missing_elbow(self):
        self.assertEqual(select_elbow([16, 32, 64, 128], [10, 8, 4, 3]), 2)
        with self.assertRaises(ValueError):
            select_elbow([16, 32, 64], [10, 10, 10])

    def test_two_centers_use_inverse_distance_and_handle_exact_ties(self):
        vectors = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        centers = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        ratings = torch.tensor([1, 5, 4])
        prediction = cluster_prediction(vectors, centers, ratings, 2)
        torch.testing.assert_close(prediction, torch.tensor([3.0, 3.0], dtype=torch.float64))
        centers = torch.tensor([[0.9, 0.0], [0.6, 0.0]])
        prediction = cluster_prediction(vectors[:1], centers, torch.tensor([1, 5]), 2)
        torch.testing.assert_close(prediction, torch.tensor([1.8], dtype=torch.float64), atol=1e-6, rtol=0)

    def test_model_and_contrastive_loss_train_on_cpu(self):
        model = PairModel(4, 3, 2, vector_width=8)
        vectors, scores = model(torch.randn(3, 4), torch.tensor([0, 1, -1]), torch.tensor([0, 1, -1]))
        labels = torch.tensor([1.0, 3.0, 5.0])
        loss = (scores - labels).square().mean() + 0.1 * ordinal_loss(vectors, labels, 0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(model.user_vectors.weight.grad.is_sparse)
        self.assertEqual(float(ordinal_loss(vectors[:1], labels[:1], 0.1).detach()), 0.0)

    def test_id_dropout_masks_training_ids_and_keeps_inference_ids(self):
        model = PairModel(4, 3, 2, vector_width=8, id_dropout=1.0)
        features = torch.randn(3, 4)
        users = torch.tensor([0, 1, 2])
        businesses = torch.tensor([0, 1, 0])
        missing = torch.full_like(users, -1)
        model.train()
        masked, _ = model(features, users, businesses)
        empty, _ = model(features, missing, missing)
        torch.testing.assert_close(masked, empty)
        model.eval()
        full, _ = model(features, users, businesses)
        self.assertFalse(torch.allclose(full, masked))


if __name__ == '__main__':
    unittest.main()
