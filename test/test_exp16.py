import unittest

import numpy as np
import torch

from experiments.exp16.run import batches, category_distances, predict_batch, predict_matrix


class Exp16Tests(unittest.TestCase):
    def test_rating_groups_and_distinct_business_reviews(self):
        scores = torch.tensor([[.9, .1, .5], [.8, .85, .7]])
        users = [(10, 0, 1), (11, 0, 5)]
        businesses = [(20, 1), (21, 5), (22, 4)]
        result = predict_matrix(scores, users, businesses, baseline=3, fraction=.5, shrinkage=5)
        self.assertEqual(result['selected_pairs'], 2)
        self.assertEqual(result['pool_size'], 2)
        self.assertAlmostEqual(result['pool_rating'], (1 * .9 + 5 * .85) / 1.75, places=6)
        self.assertAlmostEqual(result['confidence'], 1.75 / 7, places=6)

    def test_top_fraction_is_global_within_each_group(self):
        scores = torch.tensor([[.9, .8], [.7, .1]])
        users = [(10, 0, 5), (11, 0, 5)]
        businesses = [(20, 5), (21, 5)]
        result = predict_matrix(scores, users, businesses, 3, .5, 5, include_matches=True)
        self.assertEqual({(u, b) for u, b, _ in result['matches']}, {(0, 0), (0, 1)})

    def test_excludes_self_matches_and_handles_empty_or_negative_pools(self):
        result = predict_matrix(torch.tensor([[1.]]), [(1, 0, 5)], [(1, 5)], 3.5, 1, 5)
        self.assertEqual(result['selected_pairs'], 0)
        self.assertEqual(result['stars'], 3.5)
        result = predict_matrix(torch.tensor([[-.5, 0.0]]), [(1, 0, 5)], [(2, 5), (3, 5)], 3.5, 1, 5)
        self.assertEqual(result['stars'], 3.5)
        self.assertEqual(result['pool_size'], 2)

    def test_category_distance_and_missing_categories(self):
        assignments = np.array([0, 1, -1])
        distances = np.array([[0., .5], [.5, 0.]])
        reviews = [(10, 0, 5), (11, 1, 3), (12, 2, 1)]
        self.assertEqual(category_distances(reviews, 0, assignments, distances, .4), [0., .5, .4])
        self.assertEqual(category_distances(reviews, None, assignments, distances, .4), [0., 0., 0.])

    def test_penalty_changes_selected_review_and_saved_scores(self):
        vectors = torch.tensor([[.8, .6], [.9, .43589], [1., 0.]])
        cases = [dict(user_reviews=[(0, 0, 5), (1, 1, 5)], business_reviews=[(2, 5)],
                      baseline=3, target_cluster=0)]
        predict_batch(cases, vectors, torch.device('cpu'), .5, 5, np.array([0, 1, 0]),
                      np.array([[0, .5], [.5, 0]]), .5, .4, True)
        match = cases[0]['matches'][0]
        self.assertEqual(match['user_review_id_num'], 0)
        self.assertAlmostEqual(match['score'], .8, places=6)
        self.assertAlmostEqual(match['cosine_similarity'], .8, places=6)

    def test_optional_matches_include_both_review_ids_and_similarity(self):
        vectors = torch.tensor([[1., 0.], [0., 1.], [.6, .8]])
        cases = [dict(user_reviews=[(0, 0, 5), (1, 0, 5)], business_reviews=[(2, 5)], baseline=3,
                      target_cluster=None)]
        predict_batch(cases, vectors, torch.device('cpu'), .5, 5, np.array([0]), np.array([[0]]), 0, .4, True)
        match = cases[0]['matches'][0]
        self.assertEqual((match['user_review_id_num'], match['business_review_id_num']), (1, 2))
        self.assertAlmostEqual(match['score'], .8, places=6)

    def test_variable_shapes_and_batch_budget(self):
        vectors = torch.tensor([[1., 0.], [0., 1.], [.6, .8], [-1., 0.]])
        cases = [dict(user_reviews=[(0, 0, 5)], business_reviews=[(1, 2), (2, 5)], baseline=3, target_cluster=None),
                 dict(user_reviews=[(1, 0, 4), (2, 0, 4)], business_reviews=[(0, 4)], baseline=3.5, target_cluster=None)]
        predict_batch(cases, vectors, torch.device('cpu'), .5, 5, np.array([0]), np.array([[0]]), 0, .4)
        for case in cases:
            user = vectors[[review[0] for review in case['user_reviews']]]
            business = vectors[[review[0] for review in case['business_reviews']]]
            expected = predict_matrix(user @ business.T, case['user_reviews'], case['business_reviews'],
                                      case['baseline'], .5, 5)
            self.assertAlmostEqual(case['stars'], expected['stars'])
            self.assertEqual(case['pair_count'], expected['pair_count'])
        self.assertEqual([len(group) for group in batches(cases, 2, 8)], [2])
        self.assertEqual([len(group) for group in batches(cases, 2, 1)], [1, 1])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_and_cpu_agree(self):
        vectors = torch.tensor([[1., 0.], [0., 1.], [.6, .8], [-1., 0.]])
        cpu = [dict(user_reviews=[(0, 0, 5), (1, 0, 5)], business_reviews=[(1, 2), (2, 5)], baseline=3,
                    target_cluster=None)]
        gpu = [dict(cpu[0])]
        predict_batch(cpu, vectors, torch.device('cpu'), .5, 5, np.array([0]), np.array([[0]]), 0, .4)
        predict_batch(gpu, vectors.to('cuda'), torch.device('cuda'), .5, 5, np.array([0]), np.array([[0]]), 0, .4)
        self.assertAlmostEqual(cpu[0]['stars'], gpu[0]['stars'], places=6)


if __name__ == '__main__':
    unittest.main()
