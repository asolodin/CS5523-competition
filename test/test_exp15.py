from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import requests

from experiments.exp15.predict import predict_rating, similarity_weight
from experiments.exp15.run import find_pool, pick_reviews, sample_targets, target_baseline
from experiments.exp15.search import build_pool, get_result, rating_group, search


class Response:
    def raise_for_status(self):
        pass

    def json(self):
        return {'root': {'coverage': {'full': True}, 'children': [{'relevance': .8, 'fields': {}}]}}


class Exp15Tests(unittest.TestCase):
    def test_prediction_weights_reviews_once_and_blends_by_strength(self):
        pool = [{'stars': 5, 'paths': [{'first_score': .9, 'second_score': None},
                                      {'first_score': .8, 'second_score': .8}]},
                {'stars': 1, 'paths': [{'first_score': .8, 'second_score': .75}]}]
        result = predict_rating(pool, baseline=3.0, shrinkage=5.0)
        self.assertAlmostEqual(result['rating_weights'][5], .9)
        self.assertAlmostEqual(result['rating_weights'][1], .6)
        self.assertEqual(result['rating_counts'][5], 1)
        self.assertEqual(result['rating_counts'][1], 1)
        self.assertAlmostEqual(result['pool_rating'], 3.4)
        self.assertAlmostEqual(result['confidence'], 1.5 / 7)
        self.assertAlmostEqual(result['stars'], 3 + .4 * 1.5 / 7)

    def test_empty_or_nonpositive_similarity_uses_baseline(self):
        self.assertEqual(predict_rating([], 4.2, 5)['stars'], 4.2)
        pool = [{'stars': 1, 'paths': [{'first_score': -.1, 'second_score': None}]}]
        self.assertEqual(predict_rating(pool, 4.2, 5)['stars'], 4.2)
        self.assertEqual(similarity_weight({'first_score': .9, 'second_score': -.2}), 0)

    def test_selects_across_ratings_when_more_than_limit(self):
        reviews = [{'review_id_num': n, 'stars': rating}
                   for n, rating in enumerate([5] * 10 + [1, 2, 3, 4], 1)]
        selected = pick_reviews(reviews, 10)
        self.assertEqual(len(selected), 10)
        self.assertEqual({row['stars'] for row in selected}, {1, 2, 3, 4, 5})
        self.assertEqual(pick_reviews(reviews[:3], 10), reviews[:3])

    def test_stratified_sample_is_reproducible(self):
        targets = [{'user_id': f'u{i}', 'business_id': 'b'} for i in range(4)]
        users = {f'u{i}': i for i in range(4)}
        counts = {(1, 0): 2, (2, 0): 6, (3, 0): 15}
        sample = sample_targets(targets, users, {'b': 0}, np.array([0]), counts, 4, 42)
        self.assertEqual([row['history_group'] for row in sample], ['0', '1–3', '4–10', '11+'])
        self.assertEqual(sample, sample_targets(targets, users, {'b': 0}, np.array([0]), counts, 4, 42))

    def test_search_selects_top_ten_percent_without_cutoff(self):
        source = {'review_id_num': 7, 'stars': 4}
        hits = [{'relevance': .5, 'fields': {'review_id_num': 20}},
                {'relevance': -.1, 'fields': {'review_id_num': 21}}]
        responses = [{'fields': {'totalCount': 19}}, {'children': hits}]
        with patch('experiments.exp15.search.get_result', side_effect=responses) as mocked:
            result = search('http://vespa', 10, source, np.ones(384), .1, 100)
        self.assertEqual([hit['review_id_num'] for hit in result], [20, 21])
        self.assertEqual(result[-1]['score'], -.1)
        query = mocked.call_args.kwargs if mocked.call_args.kwargs else mocked.call_args.args[1]
        self.assertIn('business_id_num = 10', query['yql'])
        self.assertIn('stars in (3,4)', query['yql'])
        self.assertIn('!(review_id_num = 7)', query['yql'])
        self.assertEqual(query['hits'], 2)
        self.assertEqual(rating_group(2), (1, 2))

    def test_search_splits_large_ranked_results_without_losing_top_hits(self):
        def response(endpoint, body):
            if 'range(review_id_num, 0, 1200)' in body['yql']:
                first, last = 0, 1200
            elif 'range(review_id_num, 0, 600)' in body['yql']:
                first, last = 0, 600
            else:
                first, last = 601, 1200
            if body['hits'] == 0:
                return {'fields': {'totalCount': last - first + 1}}
            ids = list(range(last, first - 1, -1))[body['offset']:body['offset'] + body['hits']]
            return {'children': [{'relevance': i / 1200, 'fields': {'review_id_num': i}} for i in ids]}

        with patch('experiments.exp15.search.get_result', side_effect=response):
            result = search('http://vespa', 10, {'review_id_num': 2000, 'stars': 5}, np.ones(384), 1.0, 1200)
        self.assertEqual(len(result), 1201)
        self.assertEqual([result[0]['review_id_num'], result[-1]['review_id_num']], [1200, 0])
        self.assertEqual(len({hit['review_id_num'] for hit in result}), 1201)

    def test_training_excludes_target_user_from_business_search(self):
        responses = [{'fields': {'totalCount': 1}}, {'children': []}]
        with patch('experiments.exp15.search.get_result', side_effect=responses) as mocked:
            search('http://vespa', 10, {'review_id_num': 7, 'stars': 4}, np.ones(384), .1, 100, 8)
        self.assertIn('!(user_id_num = 8)', mocked.call_args.args[1]['yql'])

    def test_training_excludes_target_pair_from_sources_and_user_mean(self):
        target = {'user_id': 'u', 'business_id': 'b', 'user_num': 1, 'business_num': 0, 'cluster': 0}
        own = {'review_id_num': 1, 'stars': 1, 'business_id_num': 0}
        other = {'review_id_num': 2, 'stars': 5, 'business_id_num': 9}
        reviews = defaultdict(list, {(1, 0): [own, other], (1, None): [own, other]})
        args = SimpleNamespace(review_limit=10, top_fraction=.1, exclude_target_pair=True)
        with patch('experiments.exp15.run.build_pool', return_value=[]) as mocked:
            find_pool(target, reviews, np.array([[.1]]), np.array([True]), None, None, 'http://vespa', args)
        self.assertEqual(mocked.call_args.args[2], [other])
        self.assertEqual(mocked.call_args.args[-1], 1)
        baseline = ({'u': 3}, {'b': 3}, {'b': 4}, 3)
        self.assertEqual(target_baseline(target, reviews, baseline, True), 4.75)
        self.assertEqual(target_baseline(target, reviews, baseline, False), 3.25)

    def test_search_retries_transient_connection_reset(self):
        with patch('experiments.exp15.search.requests.post', side_effect=[requests.ConnectionError('reset'), Response()]) as post, \
             patch('experiments.exp15.search.time.sleep') as sleep:
            root = get_result('http://vespa', {})
        self.assertEqual(len(root['children']), 1)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_pool_deduplicates_target_reviews_and_keeps_scores(self):
        sources = [{'review_id_num': 0, 'stars': 4}, {'review_id_num': 1, 'stars': 3}]
        hit = {'review_id_num': 4, 'business_id_num': 5, 'business_name': 'Target', 'stars': 3,
               'text': 'Review', 'score': .5}
        with ThreadPoolExecutor(max_workers=1) as executor, patch('experiments.exp15.search.search', return_value=[hit]):
            pool = build_pool('http://vespa', 5, sources, np.zeros((6, 384)), executor, .1)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool[0]['review_id_num'], 4)
        self.assertEqual(len(pool[0]['paths']), 2)

    def test_expands_only_when_cluster_has_no_user_reviews(self):
        target = {'user_num': 1, 'business_num': 0, 'business_id': 'target', 'cluster': 0}
        source = {'review_id_num': 1, 'stars': 5}
        reviews = defaultdict(list, {(1, 1): [source], (1, 2): [source]})
        args = SimpleNamespace(review_limit=10, top_fraction=.1)
        with patch('experiments.exp15.run.build_pool', return_value=[]) as mocked:
            attempts, cluster, pool, reason = find_pool(target, reviews, np.array([[.1, .2, .3]]),
                                                        np.array([True]), None, None, 'http://vespa', args)
        self.assertEqual(cluster, 1)
        self.assertEqual(pool, [])
        self.assertIsNotNone(reason)
        self.assertEqual([attempt['rank'] for attempt in attempts], [0, 1])
        self.assertEqual(mocked.call_count, 1)

    def test_after_three_empty_clusters_uses_all_user_reviews(self):
        target = {'user_num': 1, 'business_num': 0, 'business_id': 'target', 'cluster': 0}
        sources = [{'review_id_num': i, 'stars': 5} for i in range(12)]
        reviews = defaultdict(list, {(1, 3): sources, (1, None): sources})
        args = SimpleNamespace(review_limit=10, top_fraction=.1)
        with patch('experiments.exp15.run.build_pool', return_value=[{'stars': 5}]) as mocked:
            attempts, cluster, pool, reason = find_pool(target, reviews, np.array([[.1, .2, .3, .4]]),
                                                        np.array([True]), None, None, 'http://vespa', args)
        self.assertEqual(cluster, 'all')
        self.assertEqual(pool, [{'stars': 5}])
        self.assertIsNone(reason)
        self.assertEqual([attempt['cluster'] for attempt in attempts], [0, 1, 2, 'all'])
        self.assertEqual(len(mocked.call_args.args[2]), 12)


if __name__ == '__main__':
    unittest.main()
