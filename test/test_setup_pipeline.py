import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from src.setup_cache import Cache, FolderParser, canonical_hash, sha256, stage_key, store_digest
from src.setup_pipeline import (BASE_MODEL_SOURCES, PREVIOUS_MODEL_LOADING_SOURCES,
                                Pipeline, ROOT, verify_split)


KEY = canonical_hash({})


class Response:
    def __init__(self, content, attachment=False):
        self.content = content
        self.text = content.decode('utf-8') if not attachment else ''
        self.headers = {'Content-Disposition': 'attachment; filename="cache"'} if attachment else {}

    def raise_for_status(self):
        pass

    def close(self):
        pass

    def json(self):
        return json.loads(self.content)

    def iter_content(self, size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class SetupPipelineTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.url = 'https://drive.google.com/drive/folders/example'

    def test_public_folder_parser_reads_nested_names(self):
        parser = FolderParser()
        parser.feed('<html><title>Files</title><a href="https://drive.google.com/file/d/'
                    'aaaaaaaaaaaaaaaaaaaaaaaaa/view"><span>store.tar</span></a></html>')
        self.assertEqual(parser.files, {'store.tar': ['aaaaaaaaaaaaaaaaaaaaaaaaa']})

    def test_key_tracks_sources_dependencies_and_settings(self):
        source = self.root / 'source.py'
        source.write_text('first')
        a, _ = stage_key('a', {'dep': '1'}, {'epochs': 2}, {'source': source}, {'python': '3'})
        b, _ = stage_key('a', {'dep': '2'}, {'epochs': 2}, {'source': source}, {'python': '3'})
        self.assertNotEqual(a, b)
        source.write_text('second')
        c, _ = stage_key('a', {'dep': '1'}, {'epochs': 2}, {'source': source}, {'python': '3'})
        self.assertNotEqual(a, c)

    def test_selected_models_restore_to_their_default_checkpoint_paths(self):
        config = tomllib.loads((ROOT / 'setup.toml').read_text())
        pipeline = object.__new__(Pipeline)
        pipeline.cache = Cache(self.root / 'cache', self.url, offline=True)
        pipeline.versions = {}
        pipeline.records, pipeline.paths = {}, {}
        for name in ('exp3', 'exp10', 'exp4'):
            target = self.root / config['models'][name]
            selected = self.root / config['selected'][name]['checkpoint']
            relative = selected.relative_to(target)
            source = self.root / 'source' / name
            (source / relative).parent.mkdir(parents=True)
            (source / relative).write_text(name)
            key, recipe = stage_key(name, {}, {}, {}, {})
            pipeline.cache.pack(name, key, recipe, source)
            restored = pipeline.stage(name, target, [], {}, [],
                                      lambda _: self.fail('The cached model should be restored'))
            self.assertEqual(restored, target)
            self.assertEqual(selected.read_text(), name)

    def test_cache_key_dependency_is_pinned(self):
        project = tomllib.loads((ROOT / 'pyproject.toml').read_text())
        self.assertIn('filelock==4.3.1', project['project']['dependencies'])

    def test_experiment_defaults_use_the_configured_stores(self):
        from experiments.exp0 import run as exp0
        from experiments.exp1 import run as exp1
        from experiments.exp10 import run as exp10
        from experiments.exp16 import run as exp16

        config = tomllib.loads((ROOT / 'setup.toml').read_text())
        for experiment in (exp0, exp1, exp10, exp16):
            self.assertEqual(experiment.parse_args([]).database, ROOT / config['stores']['database'])
            self.assertEqual(experiment.parse_args(['--database', 'other.sqlite3']).database,
                             Path('other.sqlite3'))
        self.assertEqual(exp1.parse_args([]).workers, config['settings']['exp1']['workers'])
        self.assertEqual(exp10.parse_args([]).data, ROOT / config['stores']['review_features'])
        self.assertEqual(exp10.parse_args([]).checkpoint, ROOT / config['selected']['exp10']['checkpoint'])
        options = exp16.parse_args([])
        self.assertEqual(options.embeddings, ROOT / config['stores']['embeddings'])
        self.assertEqual(options.clusters, ROOT / config['selected']['exp16']['clusters'])
        self.assertEqual(options.distances, ROOT / config['selected']['exp16']['distances'])

    def test_build_reuse_and_detect_changed_file(self):
        cache = Cache(self.root / 'cache', self.url, offline=True)
        target = self.root / 'data' / 'store'
        calls = []
        def build(path):
            calls.append(1)
            path.mkdir()
            (path / 'a.txt').write_text('correct')
        first = cache.ensure('demo', KEY, {}, target, build)
        second = cache.ensure('demo', KEY, {}, target, build)
        self.assertEqual(len(calls), 1)
        self.assertEqual(store_digest(first), store_digest(second))
        (target / 'a.txt').write_text('corrupt')
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            cache.ensure('demo', KEY, {}, target, build)
        self.assertEqual((target / 'a.txt').read_text(), 'corrupt')

    def test_untracked_store_is_preserved(self):
        cache = Cache(self.root / 'cache', self.url, offline=True)
        target = self.root / 'existing'
        target.write_text('keep')
        with self.assertRaisesRegex(ValueError, 'no matching checksum'):
            cache.ensure('demo', KEY, {}, target, lambda path: None)
        self.assertEqual(target.read_text(), 'keep')

    def test_missing_archive_can_be_recreated(self):
        cache = Cache(self.root / 'cache', self.url, offline=True)
        target = self.root / 'store'
        cache.ensure('demo', KEY, {}, target, lambda p: p.write_text('hello'))
        archive = cache.root / f'demo-{KEY}.tar'
        expected = sha256(archive)
        archive.unlink()
        cache.ensure('demo', KEY, {}, target, lambda p: self.fail('unexpected build'))
        self.assertEqual(sha256(archive), expected)

    def test_compatible_migration_reuses_verified_archive(self):
        cache = Cache(self.root / 'cache', self.url, offline=True)
        target = self.root / 'store'
        old_recipe = {'version': 1}
        old_key = canonical_hash(old_recipe)
        cache.ensure('demo', old_key, old_recipe, target, lambda p: p.write_text('data'))
        recipe = {'version': 2}
        key = canonical_hash(recipe)
        self.assertTrue(cache.migrate('demo', key, recipe, target, old_key))
        result = cache.ensure('demo', key, recipe, target, lambda p: self.fail('unexpected build'))
        self.assertEqual(result['recipe'], recipe)
        self.assertEqual(target.read_text(), 'data')

    def test_model_loading_refactor_reuses_only_the_reviewed_recipe(self):
        files = ('src/setup_pipeline.py', 'experiments/exp4/train.py', 'experiments/exp4/selector.py',
                 'experiments/exp4/predictors.py', *BASE_MODEL_SOURCES)
        recipe = {'name': 'exp4', 'source_sha256': {path: sha256(ROOT / path) for path in files},
                  'settings': {}, 'dependencies': {}, 'versions': {}, 'format': 1}
        previous = copy.deepcopy(recipe)
        for path in BASE_MODEL_SOURCES:
            previous['source_sha256'].pop(path)
        previous['source_sha256'].update(PREVIOUS_MODEL_LOADING_SOURCES)
        pipeline = object.__new__(Pipeline)
        self.assertIn(previous, list(pipeline.previous_recipes('exp4', recipe)))
        changed = copy.deepcopy(recipe)
        changed['source_sha256']['experiments/exp10/predictor.py'] = 'changed'
        self.assertNotIn(previous, list(pipeline.previous_recipes('exp4', changed)))

    def test_compatible_migration_can_download_the_previous_cache(self):
        origin = Cache(self.root / 'origin-cache', self.url, offline=True)
        store = self.root / 'source'
        old_recipe = {'version': 1}
        old_key = canonical_hash(old_recipe)
        origin.ensure('demo', old_key, old_recipe, store, lambda p: p.write_text('data'))
        manifest_name, archive_name = origin.names('demo', old_key)
        mid, aid = 'a' * 25, 'b' * 25
        listing = ('<html><title>Cache</title>'
                   f'<a href="https://drive.google.com/file/d/{mid}/view">{manifest_name}</a>'
                   f'<a href="https://drive.google.com/file/d/{aid}/view">{archive_name}</a></html>').encode()
        payload = {mid: (origin.root / manifest_name).read_bytes(), aid: (origin.root / archive_name).read_bytes()}
        def get(url, params=None, **kwargs):
            return Response(listing) if 'embeddedfolderview' in url else Response(payload[params['id']], attachment=True)
        cache = Cache(self.root / 'download-cache', self.url)
        target = self.root / 'restored'
        recipe = {'version': 2}
        key = canonical_hash(recipe)
        with patch('src.setup_cache.requests.get', side_effect=get):
            self.assertTrue(cache.migrate('demo', key, recipe, target, old_key))
        self.assertEqual(target.read_text(), 'data')
        self.assertEqual(json.loads(cache.local_manifest('demo', key).read_text())['recipe'], recipe)

    def test_model_settings_are_independent(self):
        import tomllib
        config = tomllib.loads((ROOT / 'setup.toml').read_text())
        config['settings']['exp3']['epochs'] = 3
        config['settings']['exp10']['epochs'] = 7
        config['settings']['exp4']['epochs'] = 9
        pipeline = object.__new__(Pipeline)
        pipeline.config = config
        pipeline.settings = config['settings']
        pipeline.paths = {'database': self.root / 'database', 'full_history': self.root / 'full',
                          'review_features': self.root / 'features', 'split': self.root / 'split'}
        seen = {}
        def stage(name, target, dependencies, settings, sources, builder, direct_build=False):
            seen[name] = settings
            if name != 'exp4':
                builder(target)
            return target
        pipeline.stage = stage
        with patch('src.setup_pipeline.run_module') as run:
            pipeline.models()
        self.assertEqual([seen[name]['epochs'] for name in ('exp3', 'exp10', 'exp4')], [3, 7, 9])
        self.assertEqual([call.kwargs['device'] for call in run.call_args_list], ['auto', 'auto'])
        self.assertIn(3, run.call_args_list[0].args)
        self.assertIn(7, run.call_args_list[1].args)

    def test_changed_settings_preserve_existing_store(self):
        pipeline = object.__new__(Pipeline)
        pipeline.cache = Cache(self.root / 'cache', self.url, offline=True)
        pipeline.versions = {}
        pipeline.records, pipeline.paths = {}, {}
        target = self.root / 'model'
        original = pipeline.stage('demo', target, [], {'epochs': 1}, [], lambda p: p.write_text('first'))
        updated = pipeline.stage('demo', target, [], {'epochs': 2}, [], lambda p: p.write_text('second'))
        self.assertNotEqual(original, updated)
        self.assertEqual(original.read_text(), 'first')
        self.assertEqual(updated.read_text(), 'second')
        repeated = pipeline.stage('demo', target, [], {'epochs': 2}, [],
                                  lambda p: self.fail('the selected version should be reused'))
        self.assertEqual(updated, repeated)

    def test_remote_restore_verifies_archive_and_each_file(self):
        origin = Cache(self.root / 'origin-cache', self.url, offline=True)
        store = self.root / 'source'
        def build(path):
            path.mkdir()
            (path / 'a').write_text('alpha')
            (path / 'b').write_text('beta')
        manifest = origin.ensure('demo', KEY, {}, store, build)
        mname, aname = origin.names('demo', KEY)
        mid, aid = 'a' * 25, 'b' * 25
        listing = ('<html><title>Cache</title>'
                   f'<a href="https://drive.google.com/file/d/{mid}/view"><span>{mname}</span></a>'
                   f'<a href="https://drive.google.com/file/d/{aid}/view"><span>{aname}</span></a></html>').encode()
        payload = {mid: (origin.root / mname).read_bytes(), aid: (origin.root / aname).read_bytes()}
        def get(url, params=None, **kwargs):
            if 'embeddedfolderview' in url:
                return Response(listing)
            return Response(payload[params['id']], attachment=True)
        destination = self.root / 'destination'
        remote = Cache(self.root / 'download-cache', self.url)
        with patch('src.setup_cache.requests.get', side_effect=get):
            restored = remote.restore('demo', KEY, destination)
        self.assertEqual(store_digest(restored), store_digest(manifest))
        self.assertEqual((destination / 'a').read_text(), 'alpha')
        self.assertEqual((destination / 'b').read_text(), 'beta')

    def test_rejects_corrupt_remote_archive(self):
        origin = Cache(self.root / 'origin-cache', self.url, offline=True)
        store = self.root / 'source'
        origin.ensure('demo', KEY, {}, store, lambda p: p.write_text('source'))
        mname, aname = origin.names('demo', KEY)
        mid, aid = 'a' * 25, 'b' * 25
        listing = ('<html><title>Cache</title>'
                   f'<a href="https://drive.google.com/file/d/{mid}/view">{mname}</a>'
                   f'<a href="https://drive.google.com/file/d/{aid}/view">{aname}</a></html>').encode()
        payload = {mid: (origin.root / mname).read_bytes(), aid: b'corrupt'}
        def get(url, params=None, **kwargs):
            return Response(listing) if 'embeddedfolderview' in url else Response(payload[params['id']], True)
        remote = Cache(self.root / 'download-cache', self.url)
        with patch('src.setup_cache.requests.get', side_effect=get):
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                remote.restore('demo', KEY, self.root / 'destination')
        self.assertFalse((self.root / 'destination').exists())

    def test_rejects_traversal_in_archive(self):
        cache = Cache(self.root / 'cache', self.url, offline=True)
        archive = self.root / 'evil.tar'
        with tarfile.open(archive, 'w') as tar:
            info = tarfile.TarInfo('payload/../../escape')
            info.size = 1
            tar.addfile(info, io.BytesIO(b'x'))
        manifest = {'kind': 'directory', 'files': {'safe': {'size': 1, 'sha256': hashlib.sha256(b'x').hexdigest()}}}
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            cache.extract(manifest, archive, self.root / 'destination')
        self.assertFalse((self.root / 'escape').exists())

    def test_split_checks_every_pinned_file(self):
        split = self.root / 'split'
        split.mkdir()
        (split / 'manifest.json').write_text('{}')
        (split / 'train.jsonl').write_text('train')
        expected = {'train.jsonl': sha256(split / 'train.jsonl')}
        verify_split(split, expected)
        (split / 'train.jsonl').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            verify_split(split, expected)


if __name__ == '__main__':
    unittest.main()
