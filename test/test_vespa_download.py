import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vespa.download import download


class FakeResponse:
    def __init__(self, content):
        self.content = content
        self.headers = {'Content-Disposition': 'attachment; filename="file"'}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.content


class DownloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Path('tmp/scratch').mkdir(parents=True, exist_ok=True)

    def test_download_verifies_checksum_and_reuses_archive(self):
        content = b'archive bytes'
        checksum = f'{hashlib.sha256(content).hexdigest()}  index.tar.gz\n'.encode()
        def get(url, *, params, **kwargs):
            return FakeResponse(checksum if params['id'] == 'checksum' else content)
        with TemporaryDirectory(dir='tmp/scratch') as directory, patch('vespa.download.requests.get', side_effect=get):
            path = download('archive', 'checksum', Path(directory))
            self.assertEqual(path.read_bytes(), content)
            self.assertEqual((Path(directory) / 'index.tar.gz.sha256').read_bytes(), checksum)
            self.assertEqual(download('archive', 'checksum', Path(directory)), path)

    def test_bad_archive_is_not_published(self):
        checksum = f'{hashlib.sha256(b"expected").hexdigest()}  index.tar.gz\n'.encode()
        def get(url, *, params, **kwargs):
            return FakeResponse(checksum if params['id'] == 'checksum' else b'different')
        with TemporaryDirectory(dir='tmp/scratch') as directory, patch('vespa.download.requests.get', side_effect=get):
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                download('archive', 'checksum', Path(directory))
            self.assertFalse((Path(directory) / 'index.tar.gz').exists())


if __name__ == '__main__':
    unittest.main()
