"""Direct review search and deduplicated target-business pools."""

import math
import time

import requests


def rating_group(stars):
    return (1, 2) if stars <= 2 else (3, 4) if stars <= 4 else (5,)


def get_result(endpoint, body):
    for attempt in range(5):
        response = None
        try:
            response = requests.post(endpoint + '/search/', json=body, timeout=(10, 150))
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4 or (response is not None and response.status_code not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(2 ** attempt)
    root = response.json()['root']
    if root.get('errors') or not root.get('coverage', {}).get('full'):
        raise ValueError(f"Incomplete Vespa result: {root.get('errors')}")
    return root


def search(endpoint, business_num, source, vector, fraction, last_review_id, exclude_user_num=None):
    review_id = source['review_id_num']
    band = ','.join(map(str, rating_group(source['stars'])))
    vector_values = vector.astype(float).tolist()

    def query(first, last):
        yql = ('select review_id_num, user_id_num, business_id_num, stars, text, business_name '
               f'from ltr_review where business_id_num = {business_num} and stars in ({band}) '
               f'and !(review_id_num = {review_id}) and range(review_id_num, {first}, {last})')
        if exclude_user_num is not None:
            yql += f' and !(user_id_num = {exclude_user_num})'
        return {'yql': yql, 'hits': 0, 'ranking.profile': 'exp15_review', 'timeout': '120s',
                'input.query(review_vector)': {'values': vector_values}}

    def collect(first, last, limit, count=None):
        body = query(first, last)
        count = get_result(endpoint, body)['fields']['totalCount'] if count is None else count
        limit = min(limit, count)
        if limit > 1100:
            midpoint = (first + last) // 2
            left = collect(first, midpoint, limit)
            right = collect(midpoint + 1, last, limit)
            return sorted(left + right, key=lambda hit: (-hit['score'], hit['review_id_num']))[:limit]
        matches = []
        for offset in range(0, limit, 100):
            body['offset'] = offset
            body['hits'] = min(100, limit - offset)
            root = get_result(endpoint, body)
            matches.extend({'score': hit['relevance'], **hit['fields']} for hit in root.get('children', []))
        return matches

    body = query(0, last_review_id)
    count = get_result(endpoint, body)['fields']['totalCount']
    return collect(0, last_review_id, math.ceil(count * fraction), count)


def build_pool(endpoint, business_num, sources, vectors, executor, fraction, exclude_user_num=None):
    searches = executor.map(lambda source: search(endpoint, business_num, source,
                                                    vectors[source['review_id_num']], fraction, len(vectors) - 1,
                                                    exclude_user_num), sources)
    pool = {}
    for source, hits in zip(sources, searches, strict=True):
        for hit in hits:
            review_id = hit['review_id_num']
            path = {'source_review_id': source['review_id_num'], 'source_stars': source['stars'],
                    'first_review_id': review_id, 'first_business': hit['business_name'],
                    'first_stars': hit['stars'], 'first_score': hit['score'], 'second_score': None}
            if review_id not in pool:
                pool[review_id] = {'review_id_num': review_id, 'stars': hit['stars'],
                                   'text': hit['text'], 'paths': []}
            pool[review_id]['paths'].append(path)
    return list(pool.values())
