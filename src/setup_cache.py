"""Content-addressed, checksummed artifacts in a public Drive folder."""

from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from uuid import uuid4

import requests

# Only these reviewed versions may reuse artifacts from compatible refactors.
MIGRATION_TARGETS = {
    'src/setup_pipeline.py': 'efc5eaf8d6ec20029e987e2bc15ff1f73b7fd6fd87b6f5156a503b62ecced6fb',
    'experiments/exp4/train.py': 'eeea9bdfb232a3528e5097a897d4f4974636d5bff13491d4429f25e01ab82f1f',
    'experiments/exp4/selector.py': 'ab4ee29214dea086be1aafa4709b0e2803d4e745392cbc3bb1f7adb4d34d3920',
    'experiments/exp4/predictors.py': '22bd870c99bd571899573753200a1c88d7b70f29c14ee592c4f8b869160b65ad',
    'experiments/exp1/predictor.py': '6928c3d482397e318f2fccd795b015ac85451ce6e34188fe0276f89ecfd660de',
    'experiments/exp3/predictor.py': '4314553227569a59228fe46c0fe557472d55c8d0f8956bd1bad9a94f4b735587',
    'experiments/exp10/predictor.py': 'f0d2fd2e541353ca20bc8baf6ebc6f6834197348cf53362fb6e6e59ec55e4b22',
    'src/pair_model.py': '3617939070a936a910894977669806d2d96b48ecda4263e6d7843a0b6f472b87',
}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class FolderParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = None
        self.files = {}

    def handle_starttag(self, tag, attrs):
        if tag != 'a':
            return
        href = dict(attrs).get('href', '')
        match = re.match(r'https://drive\.google\.com/file/d/([-\w]{25,})/view', href)
        self.current = [match.group(1), ''] if match else None

    def handle_data(self, data):
        if self.current is not None:
            self.current[1] += data

    def handle_endtag(self, tag):
        if tag == 'a' and self.current is not None:
            file_id, name = self.current
            self.files.setdefault(name.strip(), []).append(file_id)
            self.current = None


def folder_files(url):
    match = re.match(r'https://drive\.google\.com/drive/(?:u/\d+/)?folders/([-\w]+)', url)
    if not match:
        raise ValueError('cache.folder_url must be a Google Drive folder URL')
    response = requests.get('https://drive.google.com/embeddedfolderview',
                            params={'id': match.group(1)}, timeout=(15, 60))
    response.raise_for_status()
    parser = FolderParser()
    parser.feed(response.text)
    if '<title' not in response.text.lower():
        raise ValueError('Drive folder listing is unavailable or not public')
    return parser.files


def drive_response(file_id):
    response = requests.get('https://drive.usercontent.google.com/download',
                            params={'id': file_id, 'export': 'download', 'confirm': 't'},
                            stream=True, timeout=(15, 120))
    response.raise_for_status()
    if 'attachment' not in response.headers.get('Content-Disposition', '').lower():
        response.close()
        raise ValueError('Drive did not return a downloadable file')
    return response


def files_at(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f'Symlink is not allowed in a cache store: {path}')
    if path.is_file():
        return {'payload': path}
    if not path.is_dir():
        raise FileNotFoundError(path)
    result = {}
    for item in sorted(path.rglob('*')):
        if item.is_symlink():
            raise ValueError(f'Symlink is not allowed in a cache store: {item}')
        if item.is_file():
            result[item.relative_to(path).as_posix()] = item
    if not result:
        raise ValueError(f'Cache store is empty: {path}')
    return result


def snapshot(path):
    return {name: {'sha256': sha256(file), 'size': file.stat().st_size}
            for name, file in files_at(path).items()}


def verify(path, expected):
    actual = files_at(path)
    if set(actual) != set(expected):
        raise ValueError(f'Files in {path} differ from its checksum manifest')
    for name, file in actual.items():
        item = expected[name]
        if file.stat().st_size != item['size'] or sha256(file) != item['sha256']:
            raise ValueError(f'Checksum mismatch: {file}')


def write_archive(path, destination):
    path = Path(path)
    with tarfile.open(destination, 'w') as tar:
        for rel, file in files_at(path).items():
            entry = tarfile.TarInfo('payload' if path.is_file() else f'payload/{rel}')
            entry.size = file.stat().st_size
            entry.mode = 0o600
            with file.open('rb') as stream:
                tar.addfile(entry, stream)


def validate_manifest(manifest, name, key):
    if (manifest.get('format') != 1 or manifest.get('name') != name or
            manifest.get('key') != key or canonical_hash(manifest.get('recipe')) != key or
            manifest.get('kind') not in ('file', 'directory')):
        raise ValueError(f'Invalid cache manifest for {name}')


def store_digest(manifest):
    return canonical_hash(manifest['files'])


def stage_key(name, dependencies, settings, source_files, versions):
    recipe = {'name': name, 'dependencies': dependencies, 'settings': settings,
              'source_sha256': {str(name): sha256(path) for name, path in source_files.items()},
              'versions': versions, 'format': 1}
    return canonical_hash(recipe), recipe


class Cache:
    def __init__(self, root, folder_url, offline=False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.folder_url = folder_url
        self.offline = offline
        self._listing = None
        self.uploads = []

    def names(self, name, key):
        prefix = f'{name}-{key}'
        return prefix + '.manifest.json', prefix + '.tar'

    def local_manifest(self, name, key):
        return self.root / self.names(name, key)[0]

    def listing(self):
        if self._listing is None:
            self._listing = folder_files(self.folder_url)
        return self._listing

    def published(self, name, key):
        manifest_name, archive_name = self.names(name, key)
        if self.offline:
            return None
        entries = self.listing()
        if manifest_name not in entries and archive_name not in entries:
            return None
        if len(entries.get(manifest_name, [])) != 1 or len(entries.get(archive_name, [])) != 1:
            raise ValueError(f'Incomplete or ambiguous cache entries for {name}: {key}')
        with drive_response(entries[manifest_name][0]) as response:
            manifest = response.json()
        validate_manifest(manifest, name, key)
        return manifest, entries[archive_name][0]

    def pack(self, name, key, recipe, path):
        manifest_name, archive_name = self.names(name, key)
        manifest_path, archive = self.root / manifest_name, self.root / archive_name
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            validate_manifest(manifest, name, key)
            verify(path, manifest['files'])
            if not archive.exists():
                temporary = self.root / f'.{archive_name}.{uuid4().hex}.part'
                write_archive(path, temporary)
                if sha256(temporary) != manifest['archive_sha256']:
                    raise ValueError(f'Recreated cache archive differs: {temporary}')
                temporary.rename(archive)
            if not archive.is_file() or sha256(archive) != manifest['archive_sha256']:
                raise ValueError(f'Damaged cache archive: {archive}')
            self.uploads.extend((manifest_path, archive))
            return manifest
        info = snapshot(path)
        if archive.exists():
            raise FileExistsError(f'Untracked cache archive already exists: {archive}')
        temporary = self.root / f'.{archive_name}.{uuid4().hex}.part'
        write_archive(path, temporary)
        verify(path, info)
        manifest = {'format': 1, 'name': name, 'key': key, 'recipe': recipe,
                    'kind': 'file' if path.is_file() else 'directory',
                    'files': info, 'archive_sha256': sha256(temporary), 'archive_size': temporary.stat().st_size}
        temporary.rename(archive)
        with manifest_path.open('x') as stream:
            json.dump(manifest, stream, indent=2)
            stream.write('\n')
        self.uploads.extend((manifest_path, archive))
        return manifest

    def restore(self, name, key, target):
        local = self.local_manifest(name, key)
        archive = self.root / self.names(name, key)[1]
        if local.is_file() and archive.is_file():
            manifest = json.loads(local.read_text())
            validate_manifest(manifest, name, key)
            if sha256(archive) != manifest['archive_sha256']:
                raise ValueError(f'Invalid local cache package for {name}')
        else:
            published = self.published(name, key)
            if published is None:
                return None
            manifest, file_id = published
            if local.exists():
                existing = json.loads(local.read_text())
                validate_manifest(existing, name, key)
                if existing != manifest:
                    raise ValueError(f'Local and published manifests differ for {name}')
            if archive.exists():
                raise FileExistsError(f'Incomplete cache files for {name}; preserve and inspect {self.root}')
            temporary = self.root / f'.{archive.name}.{uuid4().hex}.part'
            with drive_response(file_id) as response, temporary.open('xb') as stream:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        stream.write(chunk)
            if temporary.stat().st_size != manifest['archive_size'] or sha256(temporary) != manifest['archive_sha256']:
                raise ValueError(f'Download checksum mismatch: {temporary}')
            temporary.rename(archive)
            if not local.exists():
                with local.open('x') as stream:
                    json.dump(manifest, stream, indent=2)
                    stream.write('\n')
        self.extract(manifest, archive, target)
        self.uploads.extend((local, archive))
        return manifest

    def migrate(self, name, key, recipe, target, old_key):
        """Reuse a verified store after a compatible recipe-format change."""
        old_manifest = self.local_manifest(name, old_key)
        if not old_manifest.is_file():
            if Path(target).exists():
                return False
            if self.restore(name, old_key, target) is None:
                return False
        elif not Path(target).exists():
            if self.restore(name, old_key, target) is None:
                return False
        previous = json.loads(old_manifest.read_text())
        validate_manifest(previous, name, old_key)
        verify(target, previous['files'])
        old_archive = self.root / self.names(name, old_key)[1]
        if not old_archive.is_file() or sha256(old_archive) != previous['archive_sha256']:
            raise ValueError(f'Damaged cache archive: {old_archive}')
        manifest_path = self.local_manifest(name, key)
        archive = self.root / self.names(name, key)[1]
        if manifest_path.exists() or archive.exists():
            raise FileExistsError(f'Incomplete cache migration for {name}: {self.root}')
        os.link(old_archive, archive)
        updated = {**previous, 'key': key, 'recipe': recipe}
        with manifest_path.open('x') as stream:
            json.dump(updated, stream, indent=2)
            stream.write('\n')
        print(f'Using verified existing {name} cache', flush=True)
        return True

    def extract(self, manifest, archive, target):
        target = Path(target)
        if target.exists():
            raise FileExistsError(f'Will not overwrite existing store: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.parent / f'.{target.name}.{uuid4().hex}.restore'
        is_file = manifest['kind'] == 'file'
        if not is_file:
            staging.mkdir()
        remaining = set(manifest['files'])
        with tarfile.open(archive, 'r:') as tar:
            for member in tar:
                if not member.isfile():
                    raise ValueError('Cache archives may contain only regular files')
                path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] != 'payload':
                    raise ValueError('Unsafe cache archive path')
                rel = 'payload' if is_file and path.parts == ('payload',) else '/'.join(path.parts[1:])
                if rel not in remaining:
                    raise ValueError('Unexpected or duplicate cache archive member')
                item = manifest['files'][rel]
                if member.size != item['size']:
                    raise ValueError('Cache archive member has the wrong size')
                output = staging if is_file else staging.joinpath(*PurePosixPath(rel).parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                with output.open('xb') as destination:
                    for chunk in iter(lambda: source.read(1024 * 1024), b''):
                        destination.write(chunk)
                remaining.remove(rel)
        if remaining:
            raise ValueError('Cache archive is missing files')
        verify(staging, manifest['files'])
        os.rename(staging, target)

    def ensure(self, name, key, recipe, target, build, direct_build=False):
        target = Path(target)
        manifest_path = self.local_manifest(name, key)
        if target.exists():
            if not manifest_path.is_file():
                raise ValueError(f'Existing store has no matching checksum manifest: {target}; it was preserved')
            manifest = json.loads(manifest_path.read_text())
            validate_manifest(manifest, name, key)
            verify(target, manifest['files'])
            return self.pack(name, key, recipe, target)
        restored = self.restore(name, key, target)
        if restored is not None:
            return restored
        target.parent.mkdir(parents=True, exist_ok=True)
        if direct_build:
            print(f'Building {name}', flush=True)
            build(target)
            return self.pack(name, key, recipe, target)
        staging = target.parent / f'.{target.name}.{uuid4().hex}.build'
        print(f'Building {name}', flush=True)
        build(staging)
        manifest = self.pack(name, key, recipe, staging)
        if target.exists():
            raise FileExistsError(f'Will not overwrite existing store: {target}')
        os.rename(staging, target)
        return manifest

    def report(self):
        report = self.root / f'upload-list-{uuid4().hex}.json'
        entries = [{'path': str(path.resolve()), 'sha256': sha256(path), 'size': path.stat().st_size}
                   for path in dict.fromkeys(self.uploads)]
        with report.open('x') as stream:
            json.dump({'cache_folder': self.folder_url, 'files': entries}, stream, indent=2)
            stream.write('\n')
        return report
