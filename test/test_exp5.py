import unittest
from unittest.mock import patch

import numpy as np

from experiments.exp5.run import BusinessSearch, normalized_name
from vespa.feed_businesses import document


class Response:
    def raise_for_status(self):
        pass

    def json(self):
        return {'root': {'coverage': {'full': True}, 'children': [
            {'relevance': 0.75, 'fields': {'business_id_num': 0}},
            {'relevance': 0.5, 'fields': {'business_id_num': 1}},
        ]}}


class Exp5Test(unittest.TestCase):
    def test_business_document_encodes_unknown_attributes(self):
        categories = np.array([[0.5, 0.25]], dtype=np.float32)
        fields = document((0, 'Cafe', 'Coffee', np.array([1, -128], dtype=np.int8).tobytes()), categories)
        self.assertEqual(fields['attribute_values']['values'], [1.0, -128.0])
        self.assertEqual(fields['attribute_known']['values'], [1.0, 0.0])
        self.assertEqual(fields['category_embedding']['values'], [0.5, 0.25])

    def test_name_normalization(self):
        self.assertEqual(normalized_name('  Ｃａｆｅ  PLACE  '), 'cafe place')

    def test_only_rated_businesses_above_cutoff_contribute(self):
        search = BusinessSearch.__new__(BusinessSearch)
        attributes = np.zeros(81, dtype=np.int8).tobytes()
        target = {'business_id': 'target', 'business_id_num': 0, 'name': 'Cafe', 'categories': 'Coffee',
                  'attributes': attributes, 'stars': 4.0}
        other = {'business_id': 'other', 'business_id_num': 1, 'name': 'Other', 'stars': 3.0}
        search.businesses = {'target': target, 'other': other}
        search.by_number = {0: target, 1: other}
        search.categories = np.zeros((2, 384), dtype=np.float32)
        search.names = {'cafe': [0]}
        search.users = {'user': 2}
        search.ratings = {2: {0: [{'review_id_num': 20, 'stars': 1}, {'review_id_num': 10, 'stars': 5}],
                              1: [{'review_id_num': 30, 'stars': 3}]}}
        search.baseline = ({'user': 4}, {}, {'target': 4}, 3)
        search.endpoint = 'http://example.test'
        with patch('experiments.exp5.run.LOCAL') as local:
            local.session.post.return_value = Response()
            result = search.query('user', 'target', 2)
            body = local.session.post.call_args.kwargs['json']
        self.assertEqual(result['neighbors'][0]['prediction_rating'], 1)
        self.assertEqual(len(result['neighbors']), 1)
        self.assertEqual(result['stars'], 1)
        self.assertEqual(result['method'], 'rated_businesses')
        self.assertIn('from business', body['yql'])
        self.assertIn('business_id_num in (0, 1)', body['yql'])
        self.assertEqual(body['input.query(rated_businesses)']['cells'][0]['address']['business'], '0')
        with patch('experiments.exp5.run.LOCAL') as local:
            local.session.post.return_value = Response()
            result = search.query('user', 'target', 2, min_score=0.5)
        self.assertAlmostEqual(result['stars'], (0.75 * 1 + 0.5 * 3) / 1.25)

    def test_fallback_when_no_businesses_are_rated_or_none_pass_cutoff(self):
        search = BusinessSearch.__new__(BusinessSearch)
        attributes = np.zeros(81, dtype=np.int8).tobytes()
        target = {'business_id': 'target', 'business_id_num': 0, 'name': 'Cafe', 'categories': 'Coffee',
                  'attributes': attributes, 'stars': 3.0}
        search.businesses = {'target': target}
        search.by_number = {0: target}
        search.categories = np.zeros((1, 384), dtype=np.float32)
        search.names = {'cafe': [0]}
        search.users = {'user': 2}
        search.ratings = {}
        search.baseline = ({'user': 5}, {}, {'target': 3}, 3)
        search.endpoint = 'http://example.test'
        with patch('experiments.exp5.run.LOCAL') as local:
            result = search.query('user', 'target', 10)
            local.session.post.assert_not_called()
            self.assertEqual(result['stars'], 4.5)
            self.assertEqual(result['method'], 'exp0_fallback')
            search.ratings = {2: {0: [{'review_id_num': 20, 'stars': 1}]}}
            local.session.post.return_value = Response()
            result = search.query('user', 'target', 10, min_score=1.0)
        self.assertEqual(result['stars'], 4.5)
        self.assertEqual(result['neighbors'], [])


if __name__ == '__main__':
    unittest.main()
