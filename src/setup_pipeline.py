"""Build or restore the stores and model weights for the configured experiments."""

import argparse
import copy
from datetime import datetime, timezone
from importlib import metadata as package_metadata
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tomllib
from uuid import uuid4

from filelock import FileLock

from src.setup_cache import Cache, MIGRATION_TARGETS, canonical_hash, sha256, stage_key, store_digest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SPLIT_FILES = {
    'train_review.jsonl': 'expected_train_sha256',
    'holdout_review.jsonl': 'expected_holdout_sha256',
    'holdout_targets.jsonl': 'expected_targets_sha256',
    'holdout_ratings.jsonl': 'expected_ratings_sha256',
}

# Fingerprints of the equivalent setup before settings were separated by experiment.
PREVIOUS_SOURCES = {
    'src/setup_pipeline.py': 'd468dbec09432284675990668e1bac3b97e592f959c37544332162892ba6e8db',
    'experiments/exp4/train.py': '24d1eccb34eb59ffdfab0766b5d23c035812a64bfcc741f8b39fba8af53a7cfb',
    'experiments/exp4/selector.py': '987cfddad8fb69a3988f7a162e6d62adc0d747228abc5c6dd40c33b0a6296313',
}
PREVIOUS_PIPELINES = ('d8fe3368ca588640f4ab76878c778b2fa6a581b318996d55cf5e720119c46e56',
                      '2d403dd07d9e4020be11c46aa861ddf57ca6538caa3fa959222bf61aabd93516',
                      'f1d0cc9b7ebe69d18479bda4781ec8087513d01f6bd3dab6ecd68059edd402ab',
                      '5487cf392f4fd40f800f897d34b579bf81b49514a8cbb72b0e80fbab7e7d2d07',
                      'fbf7afa6d5c55fba1a1857c62d00d1659b74b5aa917c1343139bed59ffd4ff15')

BASE_MODEL_SOURCES = ('experiments/exp1/predictor.py', 'experiments/exp3/predictor.py',
                      'experiments/exp10/predictor.py', 'src/pair_model.py')
PREVIOUS_MODEL_LOADING_SOURCES = {
    'src/setup_pipeline.py': '5487cf392f4fd40f800f897d34b579bf81b49514a8cbb72b0e80fbab7e7d2d07',
    'experiments/exp4/train.py': '3bdc7f81467860a76e086556c8ca33644c3e7e9ea722c804716d81caefac59f9',
    'experiments/exp4/selector.py': 'a19b0dcbb46108175d2f47059a56cd6a2e66b55144b1ff392b41b9203ded39e8',
    'experiments/exp4/predictors.py': 'b361f159be4779645d7488ba0596588888a2bebdab9fae0be23f1ed239288028',
    'src/pair_prediction.py': '77d1ce78445a99a180df3d1411bd19af31e92ce2f67832585671028eefeeb06d',
}

EXP4_PREVIOUS_SETTINGS = {'device': 'auto', 'workers': 12, 'epochs': 100, 'batch_size': 512,
                          'learning_rate': 0.001, 'seed': 42, 'patience': 8}


def inside_tmp(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to((ROOT / 'tmp').resolve()) or path == (ROOT / 'tmp').resolve():
        raise ValueError(f'Generated paths must be inside this project’s tmp directory: {value}')
    return path


def input_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(DATA.resolve()) or not path.is_file():
        raise ValueError(f'Input must be a file within data/: {value}')
    return path


def unique_file(root, name):
    found = sorted(Path(root).rglob(name))
    if len(found) != 1:
        raise ValueError(f'Expected exactly one {name} under {root}, found {len(found)}')
    return found[0]


def run_module(module, *args, device='auto'):
    command = [sys.executable, '-B', '-m', module, *map(str, args)]
    print('Running ' + ' '.join(command), flush=True)
    environment = os.environ.copy()
    if device == 'cpu':
        environment['CUDA_VISIBLE_DEVICES'] = ''
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def package_versions():
    result = {'python': '.'.join(map(str, sys.version_info[:3]))}
    for name in ('numpy', 'scipy', 'torch', 'faiss-cpu', 'sentence-transformers', 'transformers', 'triton', 'tokenizers', 'huggingface-hub', 'filelock'):
        try:
            result[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            result[name] = 'missing'
    return result


def verify_split(path, expected):
    path = Path(path)
    if not (path / 'manifest.json').is_file():
        raise ValueError(f'Split manifest is missing: {path}')
    for name, expected_hash in expected.items():
        file = path / name
        if not file.is_file():
            raise FileNotFoundError(file)
        if expected_hash and sha256(file) != expected_hash:
            raise ValueError(f'Split checksum mismatch: {file}')


def category_reference(database, destination, settings):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from vespa.prepare_embeddings import MODEL, REVISION, WIDTH

    if destination.exists():
        manifest = json.loads((destination / 'manifest.json').read_text())
        if not manifest.get('complete') or manifest['database_sha256'] != sha256(database):
            raise ValueError(f'Existing reference embeddings are incompatible: {destination}')
        return
    destination.mkdir(parents=True)
    cache = ROOT / 'tmp/artifacts/huggingface'
    cache.mkdir(parents=True, exist_ok=True)
    device = settings['device']
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer(MODEL, revision=REVISION, device=device, cache_folder=str(cache))
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        rows = list(db.execute('SELECT business_id_num,categories FROM businesses ORDER BY business_id_num'))
    vectors = np.zeros((len(rows), WIDTH), dtype=np.float32)
    present = [(number, value) for number, value in rows if value and value.strip()]
    batch = settings['embedding_batch_size']
    for start in range(0, len(present), batch):
        items = present[start:start + batch]
        encoded = model.encode([value for _, value in items], batch_size=batch, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
        for (number, _), vector in zip(items, encoded, strict=True):
            vectors[number] = vector
    np.save(destination / 'categories.npy', vectors)
    (destination / 'manifest.json').write_text(json.dumps({
        'complete': True, 'database_sha256': sha256(database), 'model': MODEL,
        'revision': REVISION, 'width': WIDTH, 'purpose': 'split reference categories',
    }, indent=2) + '\n')


def bootstrap_reference(config):
    split, settings = config['split'], config['settings']['split']
    database = inside_tmp(split['reference_database'])
    clusters = inside_tmp(split['reference_clusters'])
    if not database.exists():
        sample = inside_tmp('tmp/data/setup/reference_review.jsonl')
        sample.parent.mkdir(parents=True, exist_ok=True)
        with input_path(config['inputs']['training']).open('rb') as stream:
            first = stream.readline()
        if sample.exists() and sample.read_bytes() != first:
            raise ValueError(f'Existing reference input differs: {sample}')
        if not sample.exists():
            with sample.open('xb') as stream:
                stream.write(first)
        run_module('src.build_yelp_db', '--business', input_path(config['inputs']['business']),
                   '--users', input_path(config['inputs']['users']), '--reviews', sample, '--output', database)
    if not clusters.exists():
        if clusters.parent.exists():
            raise ValueError(f'Existing incomplete reference cluster directory was preserved: {clusters.parent}')
        embeddings = inside_tmp(split['reference_embeddings'])
        category_reference(database, embeddings, settings)
        builds = inside_tmp('tmp/artifacts/setup/reference_cluster_builds') / uuid4().hex
        run_module('experiments.exp14.run', '--database', database, '--embeddings', embeddings,
                   '--output', builds, '--cluster-counts', *settings['cluster_counts'],
                   '--epochs', settings['cluster_epochs'], '--seed', settings['seed'],
                   *([] if settings['device'] == 'auto' else ['--device', settings['device']]))
        source = unique_file(builds, 'clusters.npz').parent
        clusters.parent.parent.mkdir(parents=True, exist_ok=True)
        os.rename(source, clusters.parent)
    return database, clusters


def build_split(config, target, date_reference):
    split = config['split']
    if split['generator'] == 'standard':
        run_module('src.create_train_split', '--input', input_path(config['inputs']['training']), '--output', target)
        return
    if split['generator'] != 'validation_matched':
        raise ValueError(f"Unknown split generator: {split['generator']}")
    reference = date_reference or split.get('date_reference') or os.environ.get('COMPETITION_DATE_REFERENCE')
    if not reference:
        raise ValueError('The split is missing; provide --date-reference or COMPETITION_DATE_REFERENCE')
    reference = Path(reference).expanduser().resolve()
    expected = split.get('expected_date_reference_sha256')
    if expected and sha256(reference) != expected:
        raise ValueError('The date reference differs from the configured version')
    database, clusters = bootstrap_reference(config)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    before = set(parent.iterdir())
    run_module('src.create_validation_matched_split', '--date-reference', reference,
               '--train', input_path(config['inputs']['training']),
               '--validation-targets', input_path(config['inputs']['validation_targets']),
               '--validation-labels', input_path(config['inputs']['validation_labels']),
               '--database', database, '--clusters', clusters, '--output', parent)
    created = [path for path in set(parent.iterdir()) - before if (path / 'manifest.json').is_file()]
    if len(created) != 1:
        raise ValueError(f'Expected one generated split in {parent}; found {len(created)}')
    expected_files = {name: split.get(key, '') for name, key in SPLIT_FILES.items()}
    verify_split(created[0], expected_files)
    if target.exists():
        raise FileExistsError(f'Will not overwrite existing split: {target}')
    os.rename(created[0], target)


class Pipeline:
    def __init__(self, config, offline=False, date_reference=None):
        self.config = config
        self.settings = config['settings']
        self.date_reference = date_reference
        self.versions = package_versions()
        cache = config['cache']
        self.cache = Cache(inside_tmp(cache['local_dir']), cache['folder_url'], offline=offline or not cache['prefer_remote'])
        self.records = {}
        self.paths = {}
        self.data_hashes = {}

    def source_files(self, names):
        return {name: ROOT / name for name in names}

    def data_hash(self, path):
        path = Path(path)
        if path not in self.data_hashes:
            self.data_hashes[path] = sha256(path)
        return self.data_hashes[path]

    def stage(self, name, target, dependencies, settings, sources, builder, direct_build=False):
        deps = {key: store_digest(self.records[key]) for key in dependencies}
        key, recipe = stage_key(name, deps, settings, self.source_files(sources), self.versions)
        target = Path(target)
        versioned = target.with_name(f'{target.name}-{key[:12]}')
        if not direct_build and versioned.exists():
            target = versioned
        if not self.cache.local_manifest(name, key).is_file():
            for previous in self.previous_recipes(name, recipe):
                if self.cache.migrate(name, key, recipe, target, canonical_hash(previous)):
                    break
        if target.exists() and not self.cache.local_manifest(name, key).is_file():
            if direct_build:
                raise ValueError(f'Existing {name} cache is incompatible: {target}')
            target = versioned
        manifest = self.cache.ensure(name, key, recipe, target, builder, direct_build=direct_build)
        self.records[name], self.paths[name] = manifest, Path(target)
        print(f'Ready: {name} -> {target}', flush=True)
        return Path(target)

    def previous_recipes(self, name, recipe):
        """Identify equivalent recipes from earlier setup versions."""
        sources = recipe['source_sha256']
        if sources.get('src/setup_pipeline.py') != MIGRATION_TARGETS['src/setup_pipeline.py']:
            return
        for pipeline in PREVIOUS_PIPELINES:
            recent = copy.deepcopy(recipe)
            recent['source_sha256']['src/setup_pipeline.py'] = pipeline
            yield recent
        refactor_sources = ('experiments/exp4/train.py', 'experiments/exp4/selector.py',
                            'experiments/exp4/predictors.py', *BASE_MODEL_SOURCES)
        if name == 'exp4' and all(sources.get(path) == MIGRATION_TARGETS.get(path) for path in refactor_sources):
            previous = copy.deepcopy(recipe)
            for path in BASE_MODEL_SOURCES:
                previous['source_sha256'].pop(path)
            previous['source_sha256'].update(PREVIOUS_MODEL_LOADING_SOURCES)
            yield previous
        if name == 'exp4' and any(sources.get(path) != MIGRATION_TARGETS[path]
                                  for path in ('experiments/exp4/train.py', 'experiments/exp4/selector.py')):
            return
        previous = copy.deepcopy(recipe)
        for source, digest in PREVIOUS_SOURCES.items():
            if source in previous['source_sha256']:
                previous['source_sha256'][source] = digest
        if name == 'similarity':
            previous['settings'] = {'workers': 12}
        elif name in ('exp3', 'exp10'):
            if previous['settings'].pop('device') != 'auto':
                return
        elif name == 'exp4':
            if previous['settings'] != EXP4_PREVIOUS_SETTINGS:
                return
            previous['settings'] = {'workers': 12}
        yield previous

    def split(self):
        config = self.config['split']
        target = inside_tmp(config['path'])
        expected = {name: config.get(key, '') for name, key in SPLIT_FILES.items()}
        if not all(expected.values()):
            raise ValueError('Configure all four expected split checksums before using the cache')
        recipe = {'format': 1, 'name': 'split', 'expected': expected}
        key = canonical_hash(recipe)
        if target.exists():
            verify_split(target, expected)
            manifest = self.cache.pack('split', key, recipe, target)
        else:
            restored = self.cache.restore('split', key, target)
            if restored is not None:
                verify_split(target, expected)
                manifest = restored
            else:
                build_split(self.config, target, self.date_reference)
                verify_split(target, expected)
                manifest = self.cache.pack('split', key, recipe, target)
        self.records['split'], self.paths['split'] = manifest, target
        print(f'Ready: split -> {target}', flush=True)

    def data(self):
        self.split()
        stores = self.config['stores']
        exp1, exp16 = self.settings['exp1'], self.settings['exp16']
        split, train = self.paths['split'], self.paths['split'] / 'train_review.jsonl'
        database = inside_tmp(stores['database'])
        business_input = input_path(self.config['inputs']['business'])
        user_input = input_path(self.config['inputs']['users'])
        source_inputs = {'business': self.data_hash(business_input), 'users': self.data_hash(user_input),
                         'train': self.data_hash(train)}
        database = self.stage('database', database, ['split'], source_inputs,
                              ['src/build_yelp_db.py', 'src/setup_pipeline.py'],
                              lambda output: run_module('src.build_yelp_db', '--business', business_input, '--users', user_input,
                                                        '--reviews', train, '--output', output))
        db_hash = sha256(database)
        similarity = inside_tmp(stores['similarity'].format(database_sha256=db_hash))
        def build_similarity(output):
            from src.business_similarity import prepare_cache
            result = prepare_cache(database, workers=exp1['workers'])
            if result != similarity:
                raise ValueError('EXP1 similarity cache path does not match the configuration')
            if result != output:
                raise ValueError('EXP1 wrote to an unexpected location')
        self.stage('similarity', similarity, ['database'], {},
                   ['src/business_similarity.py', 'src/setup_pipeline.py'], build_similarity, direct_build=True)
        review = inside_tmp(stores['review_features'])
        self.stage('review_features', review, ['database'], {'history_scope': 'chronological'},
                   ['src/review_features.py', 'src/build_yelp_db.py', 'src/setup_pipeline.py'],
                   lambda output: run_module('src.review_features', '--database', database, '--output', output))
        full = inside_tmp(stores['full_history'])
        self.stage('full_history', full, ['database'], {'history_scope': 'full_excluding_pair'},
                   ['src/review_features.py', 'src/build_yelp_db.py', 'experiments/exp3/prepare.py', 'src/setup_pipeline.py'],
                   lambda output: run_module('experiments.exp3.prepare', '--database', database, '--output', output))
        embeddings = inside_tmp(stores['embeddings'])
        emb_settings = {k: exp16[k] for k in ('device', 'embedding_batch_size')}
        embeddings = self.stage('embeddings', embeddings, ['database'], emb_settings,
                   ['vespa/prepare_embeddings.py', 'src/setup_pipeline.py'],
                   lambda output: run_module('vespa.prepare_embeddings', '--database', database, '--output', output,
                                             '--batch-size', exp16['embedding_batch_size'], '--device', exp16['device']))
        clusters = inside_tmp(stores['clusters'])
        cluster_settings = {k: exp16[k] for k in ('device', 'cluster_counts', 'cluster_epochs', 'seed', 'expected_clusters')}
        def build_clusters(output):
            run_module('experiments.exp14.run', '--database', database, '--embeddings', embeddings,
                       '--output', output, '--cluster-counts', *exp16['cluster_counts'],
                       '--epochs', exp16['cluster_epochs'], '--seed', exp16['seed'],
                       *([] if exp16['device'] == 'auto' else ['--device', exp16['device']]))
            path = unique_file(output, 'clusters.npz')
            info = json.loads((path.parent / 'results.json').read_text())
            if info['selected_clusters'] != exp16['expected_clusters']:
                raise ValueError(f"Expected {exp16['expected_clusters']} clusters, got {info['selected_clusters']}")
        clusters = self.stage('clusters', clusters, ['database', 'embeddings'], cluster_settings,
                   ['experiments/exp14/run.py', 'src/setup_pipeline.py'], build_clusters)
        distances = inside_tmp(stores['distances'])
        self.stage('distances', distances, ['embeddings', 'clusters'], {},
                   ['experiments/exp14/encode_distances.py', 'src/setup_pipeline.py'],
                   lambda output: run_module('experiments.exp14.encode_distances', '--embeddings', embeddings,
                                             '--clusters', unique_file(clusters, 'clusters.npz'), '--output', output))
        return self

    def models(self):
        outputs = self.config['models']
        database = self.paths['database']
        settings = self.settings['exp3']
        exp3 = inside_tmp(outputs['exp3'])
        training = dict(settings)
        exp3 = self.stage('exp3', exp3, ['database', 'full_history'], training,
                   ['src/rating_mlp.py', 'src/review_features.py', 'src/setup_pipeline.py'],
                   lambda output: run_module('src.rating_mlp', '--database', database, '--data', self.paths['full_history'],
                                             '--output', output, '--epochs', settings['epochs'],
                                             '--batch-size', settings['batch_size'], '--learning-rate', settings['learning_rate'],
                                             '--seed', settings['seed'], device=settings['device']))
        settings = self.settings['exp10']
        exp10 = inside_tmp(outputs['exp10'])
        pair_settings = dict(settings)
        exp10 = self.stage('exp10', exp10, ['database', 'review_features'], pair_settings,
                   ['experiments/exp10/train.py', 'experiments/exp10/model.py', 'src/pair_model.py',
                    'src/rating_mlp.py', 'src/setup_pipeline.py'],
                   lambda output: run_module('experiments.exp10.train', '--database', database,
                       '--data', self.paths['review_features'], '--output', output, '--epochs', settings['epochs'],
                       '--batch-size', settings['batch_size'], '--learning-rate', settings['learning_rate'],
                       '--seed', settings['seed'], '--vector-width', settings['vector_width'],
                       '--id-dropout', settings['id_dropout'], '--contrastive-weight', settings['contrastive_weight'],
                       '--temperature', settings['temperature'], device=settings['device']))
        settings = self.settings['exp4']
        exp4 = inside_tmp(outputs['exp4'])
        def build_selector(output):
            run_module('experiments.exp4.train', '--database', database, '--data', self.paths['review_features'],
                       '--exp3-data', self.paths['full_history'], '--checkpoint', unique_file(exp3, 'model.pt'),
                       '--pair-checkpoint', unique_file(exp10, 'model.pt'),
                       '--targets', self.paths['split'] / 'holdout_targets.jsonl',
                       '--labels', self.paths['split'] / 'holdout_ratings.jsonl',
                       '--workers', settings['workers'], '--epochs', settings['epochs'],
                       '--batch-size', settings['batch_size'], '--learning-rate', settings['learning_rate'],
                       '--seed', settings['seed'], '--patience', settings['patience'], '--output', output,
                       device=settings['device'])
            selector = unique_file(output, 'selector.json')
            data = json.loads(selector.read_text())
            for name in ('mlp_checkpoint', 'pair_checkpoint', 'exp3_data', 'pair_data'):
                path = Path(data[name])
                path = path if path.is_absolute() else ROOT / path
                data[name] = path.resolve().relative_to(ROOT).as_posix()
            selector.write_text(json.dumps(data, indent=2) + '\n')
        self.stage('exp4', exp4, ['database', 'split', 'similarity', 'review_features', 'full_history', 'exp3', 'exp10'],
                   dict(settings),
                   ['experiments/exp4/train.py', 'experiments/exp4/selector.py', 'experiments/exp4/predictors.py',
                    'src/pearson_predictor.py', 'src/mlp_prediction.py', 'src/rating_mlp.py',
                    'src/review_features.py', 'src/setup_pipeline.py', *BASE_MODEL_SOURCES], build_selector)
        return self

    def report(self, include_models):
        report = self.cache.report()
        resolved = {name: str(path.resolve()) for name, path in self.paths.items()}
        if include_models:
            resolved.update(exp3_checkpoint=str(unique_file(self.paths['exp3'], 'model.pt')),
                            exp10_checkpoint=str(unique_file(self.paths['exp10'], 'model.pt')),
                            exp4_selector=str(unique_file(self.paths['exp4'], 'selector.json')))
        resolved.update(exp16_clusters=str(unique_file(self.paths['clusters'], 'clusters.npz')),
                        exp16_distances=str(unique_file(self.paths['distances'], 'metadata.json').parent))
        python = str(ROOT / '.venv/bin/python')
        database = resolved['database']
        def command(experiment, module):
            settings = self.settings[experiment]
            prefix = ['env', 'CUDA_VISIBLE_DEVICES='] if settings.get('device') == 'cpu' else []
            return [*prefix, python, '-m', module]

        commands = {
            'exp0': [*command('exp0', 'experiments.exp0.run'), '--database', database],
            'exp1': [*command('exp1', 'experiments.exp1.run'), '--database', database,
                     '--workers', str(self.settings['exp1']['workers'])],
            'exp16': [*command('exp16', 'experiments.exp16.run'), '--database', database,
                      '--embeddings', resolved['embeddings'], '--clusters', resolved['exp16_clusters'],
                      '--distances', resolved['exp16_distances'], '--device', self.settings['exp16']['device']],
        }
        if include_models:
            commands.update(
                exp3=[*command('exp3', 'experiments.exp3.run'), '--database', database,
                      '--data', resolved['full_history'], '--checkpoint', resolved['exp3_checkpoint']],
                exp10=[*command('exp10', 'experiments.exp10.run'), '--database', database,
                       '--data', resolved['review_features'], '--checkpoint', resolved['exp10_checkpoint']],
                exp4=[*command('exp4', 'experiments.exp4.run'), '--database', database,
                      '--selector', resolved['exp4_selector'], '--data', resolved['review_features'],
                      '--exp3-data', resolved['full_history'], '--checkpoint', resolved['exp3_checkpoint'],
                      '--pair-checkpoint', resolved['exp10_checkpoint'], '--workers', str(self.settings['exp4']['workers'])],
            )
        state = self.cache.root / f"resolved-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
        state.write_text(json.dumps({'paths': resolved, 'inference_commands': commands,
                                     'upload_list': str(report)}, indent=2) + '\n')
        print(f'Upload list: {report}', flush=True)
        print(f'Resolved paths: {state}', flush=True)
        return state


def main(include_models=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'setup.toml')
    parser.add_argument('--offline', action='store_true', help='do not query or download from Drive')
    parser.add_argument('--date-reference', type=Path, help='reference review data used only if the split needs rebuilding')
    args = parser.parse_args()
    if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
        parser.error('Run with this project’s .venv Python')
    config = tomllib.loads(args.config.read_text())
    store_types = {'database': 'sqlite', 'similarity': 'sqlite', 'review_features': 'numpy_directory',
                   'full_history': 'numpy_directory', 'embeddings': 'numpy_directory',
                   'clusters': 'cluster_directory', 'distances': 'numpy_directory'}
    model_types = {'exp3': 'torch', 'exp10': 'torch', 'exp4': 'torch_selector'}
    if config['store_types'] != store_types or config['model_types'] != model_types:
        parser.error('The configured store or model types do not match the supported experiments')
    devices = {name: values['device'] for name, values in config['settings'].items() if 'device' in values}
    if any(device not in ('auto', 'cpu', 'cuda') for device in devices.values()):
        parser.error('Each experiment device must be auto, cpu, or cuda')
    if 'cuda' in devices.values():
        import torch
        if not torch.cuda.is_available():
            parser.error('CUDA was requested but is not available')
    os.environ['HF_HOME'] = str(ROOT / 'tmp/artifacts/huggingface')
    pipeline = Pipeline(config, offline=args.offline, date_reference=args.date_reference)
    with FileLock(str(pipeline.cache.root / 'setup.lock'), timeout=0):
        try:
            pipeline.data()
            if include_models:
                pipeline.models()
            pipeline.report(include_models)
        except Exception:
            if pipeline.cache.uploads:
                print(f'Partial upload list: {pipeline.cache.report()}', flush=True)
            raise


if __name__ == '__main__':
    main()
