"""Configuration and artifact checks for EXP17."""

import hashlib
import json
from pathlib import Path
import tomllib

from src.business_similarity import prepare_cache


ROOT = Path(__file__).resolve().parents[2]


def config():
    return tomllib.loads((ROOT / 'setup.toml').read_text())


def input_paths(settings):
    stores, selected = settings['stores'], settings['selected']
    return {
        'database': ROOT / stores['database'],
        'full_history': ROOT / stores['full_history'],
        'review_features': ROOT / stores['review_features'],
        'exp3_checkpoint': ROOT / selected['exp3']['checkpoint'],
        'exp10_checkpoint': ROOT / selected['exp10']['checkpoint'],
        'embeddings': ROOT / stores['embeddings'],
        'clusters': ROOT / selected['exp16']['clusters'],
        'distances': ROOT / selected['exp16']['distances'],
    }


def fingerprint(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def input_fingerprints(paths, include_exp16):
    files = {
        'database': paths['database'],
        'exp3_checkpoint': paths['exp3_checkpoint'],
        'exp10_checkpoint': paths['exp10_checkpoint'],
        'full_history_metadata': paths['full_history'] / 'metadata.json',
        'review_features_metadata': paths['review_features'] / 'metadata.json',
    }
    for cache in ('full_history', 'review_features'):
        for name in ('user_vectors.npy', 'business_vectors.npy', 'business_stars.npy'):
            files[f'{cache}/{name}'] = paths[cache] / name
    sources = ['src/ensemble_inputs.py', 'src/pearson_predictor.py', 'src/business_similarity.py',
               'src/mlp_prediction.py', 'src/rating_mlp.py', 'src/review_features.py',
               'src/pair_prediction.py', 'src/pair_model.py', 'experiments/exp17/model.py']
    if include_exp16:
        sources.extend(('src/review_pair_predictor.py', 'src/baseline_predictor.py'))
    files.update({f'code/{name}': ROOT / name for name in sources})
    if include_exp16:
        files.update(embeddings_manifest=paths['embeddings'] / 'manifest.json',
                     review_vectors=paths['embeddings'] / 'reviews.npy', clusters=paths['clusters'],
                     distances_metadata=paths['distances'] / 'metadata.json',
                     has_categories=paths['distances'] / 'has_categories.npy')
    hashes = {name: fingerprint(path) for name, path in files.items()}
    cache = ROOT / 'tmp/sqlite' / f"exp1-{hashes['database']}.sqlite3"
    hashes['pearson_cache'] = fingerprint(cache)
    return hashes


def save_paths(paths):
    return {name: path.resolve().relative_to(ROOT).as_posix() for name, path in paths.items()}


def load_selector(path, database=None, workers=12):
    selector = json.loads(path.read_text())
    paths = {name: ROOT / value for name, value in selector['inputs'].items()}
    if database is not None:
        paths['database'] = database
    prepare_cache(paths['database'], workers=workers)
    actual = input_fingerprints(paths, 'exp16' in selector['models'])
    if actual != selector['fingerprints']:
        raise ValueError('EXP17 inputs differ from those used to train the selector')
    return selector, paths
