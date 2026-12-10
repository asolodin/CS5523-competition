import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from vespa import setup


class VespaSetupTest(unittest.TestCase):
    def setUp(self):
        scratch = setup.ROOT / 'tmp/scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def make_archive(self):
        source = self.root / 'source'
        setup.initialize_index(source)
        (source / 'var' / 'example').write_text('persistent review')
        archive = self.root / 'index.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(source / 'metadata.json', arcname='metadata.json')
            tar.add(source / 'var', arcname='var')
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive.with_name(archive.name + '.sha256').write_text(digest + '\n')
        return archive

    def test_exp15_profile_does_not_change_ltr_training_hash(self):
        application = self.root / 'application'
        profile = application / 'schemas/ltr_review/exp15_review.profile'
        profile.parent.mkdir(parents=True)
        (application / 'services.xml').write_text('<services/>')
        with patch.object(setup, 'APPLICATION', application):
            original = setup.application_hash(include_exp5=False)
            profile.write_text('rank-profile exp15_review {}')
            self.assertEqual(setup.application_hash(include_exp5=False), original)
            self.assertNotEqual(setup.application_hash(), original)

    def test_restores_verified_archive(self):
        archive = self.make_archive()
        destination = self.root / 'restored'
        setup.restore(argparse.Namespace(archive=archive, index_dir=destination))
        self.assertEqual((destination / 'var/example').read_text(), 'persistent review')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            setup.restore(argparse.Namespace(archive=archive, index_dir=destination))

    def test_rejects_corrupt_archive(self):
        archive = self.make_archive()
        archive.with_name(archive.name + '.sha256').write_text('0' * 64 + '\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            setup.restore(argparse.Namespace(archive=archive, index_dir=self.root / 'restored'))

    def test_rejects_mismatched_application(self):
        source = self.root / 'source'
        setup.initialize_index(source)
        metadata = source / 'metadata.json'
        metadata.write_text(metadata.read_text().replace(setup.BASE_IMAGE, 'another-image'))
        with self.assertRaisesRegex(ValueError, 'different'):
            setup.initialize_index(source)

    def test_index_without_exp5_profile_remains_compatible(self):
        source = self.root / 'source'
        setup.initialize_index(source)
        metadata = source / 'metadata.json'
        values = json.loads(metadata.read_text())
        values['application_sha256'] = setup.application_hash(include_exp5=False)
        metadata.write_text(json.dumps(values))
        setup.initialize_index(source)

    def test_old_application_hashes_are_preserved(self):
        self.assertEqual(setup.application_hash(include_exp5=False),
                         '829c7df4fbead2cd371dd6c2d52445de91d018b4a2fa17312e7a2b56c23c836e')
        self.assertEqual(setup.application_hash(include_business=False),
                         'e98b027b17692274645b07d9e1e7fc44fee95db6eac183a4b5c63f3f4c361b76')

    def test_index_must_be_under_tmp(self):
        with self.assertRaisesRegex(ValueError, 'tmp directory'):
            setup.index_path(setup.ROOT / 'data' / 'index')

    def test_restore_bundle_restores_matching_assets(self):
        source = self.root / 'source'
        setup.initialize_index(source)
        bundle = self.root / 'bundle'
        (bundle / 'embeddings').mkdir(parents=True)
        (bundle / 'database.sqlite3').write_bytes(b'database')
        (bundle / 'embeddings' / 'manifest.json').write_text('{"complete": true}')
        (bundle / 'embeddings' / 'reviews.npy').write_bytes(b'vectors')
        (bundle / 'embeddings' / 'categories.npy').write_bytes(b'categories')
        (bundle / 'embeddings' / 'user_sums.npy').write_bytes(b'users')
        feed = {'database_sha256': hashlib.sha256(b'database').hexdigest(),
                'embeddings_sha256': hashlib.sha256(b'{"complete": true}').hexdigest(),
                'index_id': json.loads((source / 'metadata.json').read_text())['id']}
        (source / 'feed.json').write_text(json.dumps(feed))
        archive = self.root / 'bundle.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for name in ('metadata.json', 'var', 'feed.json'):
                tar.add(source / name, arcname=name)
            tar.add(bundle, arcname='bundle')
        archive.with_name(archive.name + '.sha256').write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
        destination = self.root / 'restored'
        database = self.root / 'data/restored.sqlite3'
        embeddings = self.root / 'data/embeddings'
        args = argparse.Namespace(archive=archive, index_dir=destination,
                                  database_output=database, embeddings_output=embeddings)
        setup.restore(args)
        self.assertEqual(database.read_bytes(), b'database')
        self.assertEqual((embeddings / 'reviews.npy').read_bytes(), b'vectors')
        self.assertTrue((destination / 'feed.json').exists())

    def test_restore_business_only_bundle(self):
        source = self.root / 'source'
        setup.initialize_index(source)
        bundle = self.root / 'bundle'
        (bundle / 'embeddings').mkdir(parents=True)
        (bundle / 'database.sqlite3').write_bytes(b'database')
        (bundle / 'embeddings' / 'manifest.json').write_text('{"complete": true}')
        for name in ('reviews.npy', 'categories.npy', 'user_sums.npy'):
            (bundle / 'embeddings' / name).write_bytes(b'vectors')
        feed = {'database_sha256': hashlib.sha256(b'database').hexdigest(),
                'embeddings_sha256': hashlib.sha256(b'{"complete": true}').hexdigest(),
                'index_id': json.loads((source / 'metadata.json').read_text())['id']}
        (source / 'business_feed.json').write_text(json.dumps(feed))
        archive = self.root / 'business.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for name in ('metadata.json', 'var', 'business_feed.json'):
                tar.add(source / name, arcname=name)
            tar.add(bundle, arcname='bundle')
        archive.with_name(archive.name + '.sha256').write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
        destination = self.root / 'restored'
        args = argparse.Namespace(archive=archive, index_dir=destination,
                                  database_output=self.root / 'data/yelp.sqlite3',
                                  embeddings_output=self.root / 'data/embeddings')
        setup.restore(args)
        self.assertTrue((destination / 'business_feed.json').exists())
        self.assertEqual(args.database_output.read_bytes(), b'database')


if __name__ == '__main__':
    unittest.main()
