"""Retrieve review candidates and LTR features from Vespa."""

import re
import threading
import time

import requests


FEATURES = (
    'name_score', 'exact_name', 'category_text', 'category_similarity', 'attribute_overlap',
    'attribute_similarity', 'same_user', 'same_business', 'review_stars', 'review_id', 'review_day',
    'review_useful', 'review_funny', 'review_cool', 'business_stars', 'is_open', 'friend_count',
    'target_user_count', 'target_user_mean', 'target_business_count', 'target_business_mean',
    'reviewer_count', 'reviewer_mean', 'candidate_business_count', 'candidate_business_mean',
    'user_text_similarity', 'user_hist_similarity', 'business_hist_similarity',
    'user_star_1', 'user_star_2', 'user_star_3', 'user_star_4', 'user_star_5',
    'business_star_1', 'business_star_2', 'business_star_3', 'business_star_4', 'business_star_5',
)
LOCAL = threading.local()
RETRIEVAL_VERSION = 2


def query_body(context, profile='ltr_features', hits=50):
    user, business = context['user'], context['business']
    name = ' '.join(re.findall(r'[^\W_]+', context['name'].lower()))
    categories = ' '.join(re.findall(r'[^\W_]+', context['categories'].lower()))
    terms = [f'user_id_num = {user}', f'business_id_num = {business}']
    if name:
        terms.append('({defaultIndex:"business_name"}userInput(@business_name))')
    if categories:
        terms.append('({defaultIndex:"business_categories"}userInput(@business_categories))')
    selection = ' or '.join(terms)
    yql = (f'select review_id_num, stars, matchfeatures from ltr_review where ({selection}) '
           f'and !(user_id_num = {user} and business_id_num = {business})')
    body = {'yql': yql, 'hits': hits, 'ranking.profile': profile, 'timeout': '30s',
            'business_name': name, 'business_categories': categories}
    for name in ('target_user_count', 'target_user_mean', 'target_business_count', 'target_business_mean'):
        body[f'input.query({name})'] = context[name]
    body['input.query(target_user)'] = user
    body['input.query(target_business)'] = business
    for name in ('user_hist', 'business_hist', 'user_embedding', 'category_embedding',
                 'attribute_values', 'attribute_known'):
        body[f'input.query({name})'] = {'values': context[name]}
    body['input.query(exact_name_businesses)'] = {
        'cells': [{'address': {'business': key}, 'value': value}
                  for key, value in context['exact_name_businesses'].items()]}
    return body


def retrieve(endpoint, context, profile='ltr_features', hits=50):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    for attempt in range(5):
        response = None
        try:
            response = LOCAL.session.post(f'{endpoint}/search/', json=query_body(context, profile, hits), timeout=(5, 60))
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4 or (response is not None and response.status_code not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(2 ** attempt)
    root = response.json()['root']
    if root.get('errors'):
        raise ValueError(f"Vespa search failed: {root['errors']}")
    if not root.get('coverage', {}).get('full'):
        raise ValueError('Vespa returned incomplete search coverage')
    return root.get('children', [])


def feature_vector(hit):
    features = hit['fields']['matchfeatures']
    return [float(features[name] if name in features else features[f'{name}()']) for name in FEATURES]
