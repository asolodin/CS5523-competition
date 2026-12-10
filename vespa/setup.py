#!/usr/bin/env python3
"""Start, stop, and package the local Vespa instance."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4
import zipfile

from filelock import FileLock, Timeout


ROOT = Path(__file__).resolve().parents[1]
VESPA_DIR = ROOT / 'vespa'
APPLICATION = VESPA_DIR / 'application'
BASE_IMAGE = 'vespaengine/vespa:8.781.11'
CUDA_IMAGE = 'competition2-vespa-cuda:8.781.11'
DEFAULT_INDEX = ROOT / 'tmp/vespa/index'


def docker(*args, capture=True):
    return subprocess.run(['docker', *map(str, args)], check=True, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def inspect_container(name):
    names = docker('ps', '-a', '--format', '{{.Names}}').splitlines()
    if name not in names:
        return None
    return json.loads(docker('inspect', name))[0]


def application_hash(include_exp5=True, include_business=True, include_exp15=True):
    digest = hashlib.sha256()
    for path in sorted(APPLICATION.rglob('*')):
        if path.is_file():
            relative = path.relative_to(APPLICATION).as_posix()
            if not include_exp5 and relative == 'schemas/ltr_review/exp5_hybrid.profile':
                continue
            if (not include_exp15 or not include_exp5 or not include_business) and relative == 'schemas/ltr_review/exp15_review.profile':
                continue
            if (not include_business or not include_exp5) and (relative == 'schemas/business.sd' or relative.startswith('schemas/business/')):
                continue
            digest.update(relative.encode())
            digest.update(b'\0')
            content = path.read_bytes()
            if (not include_business or not include_exp5) and relative == 'services.xml':
                content = content.replace(b'            <document type="business" mode="index" />\n', b'')
            digest.update(content)
    return digest.hexdigest()


def application_zip(model=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(APPLICATION.rglob('*')):
            if path.is_file():
                relative = path.relative_to(APPLICATION)
                if model and relative.as_posix() == 'schemas/ltr_review.sd':
                    schema = path.read_text()
                    profile = '''\n    rank-profile ltr_predict inherits ltr_features {
        second-phase { rerank-count: 50
            expression: lightgbm("exp6.json") }
    }\n'''
                    archive.writestr(relative.as_posix(), schema[:schema.rfind('}')] + profile + '}\n')
                else:
                    archive.write(path, relative)
        if model:
            archive.write(model, 'models/exp6.json')
    return buffer.getvalue()


def index_path(path):
    path = path.resolve()
    if not path.is_relative_to((ROOT / 'tmp').resolve()) or path == (ROOT / 'tmp').resolve():
        raise ValueError('The index directory must be inside this project’s tmp directory')
    return path


def initialize_index(path, allow_application_change=False):
    manifest = path / 'metadata.json'
    if manifest.exists():
        metadata = json.loads(manifest.read_text())
        if (metadata.get('format') != 1 or not metadata.get('id') or
                metadata.get('vespa_image') != BASE_IMAGE or
                metadata.get('architecture') != platform.machine()):
            raise ValueError('Index was created for a different Vespa image or application package')
        compatible_hashes = {application_hash(), application_hash(include_exp5=False), application_hash(include_exp15=False),
                             application_hash(include_business=False)}
        if not allow_application_change and metadata.get('application_sha256') not in compatible_hashes:
            raise ValueError('Index was created for a different Vespa image or application package')
        if not (path / 'var').is_dir():
            raise ValueError(f'Index data directory is missing: {path / "var"}')
        return
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'Index directory is not empty and has no metadata: {path}')
    path.mkdir(parents=True, exist_ok=True)
    (path / 'var').mkdir()
    metadata = {'format': 1, 'id': uuid4().hex, 'vespa_image': BASE_IMAGE,
                'architecture': platform.machine(),
                'application_sha256': application_hash()}
    manifest.write_text(json.dumps(metadata, indent=2) + '\n')


def gpu_available():
    runtimes = json.loads(docker('info', '--format', '{{json .Runtimes}}'))
    return 'nvidia' in runtimes and subprocess.run(
        ['nvidia-smi', '-L'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False).returncode == 0 if shutil.which('nvidia-smi') else False


def image_for(device):
    if device == 'auto':
        device = 'cuda' if gpu_available() else 'cpu'
    if device == 'cuda':
        if not gpu_available():
            raise ValueError('CUDA requires an NVIDIA GPU and Docker NVIDIA runtime')
        images = docker('image', 'ls', '--format', '{{.Repository}}:{{.Tag}}').splitlines()
        if CUDA_IMAGE not in images:
            docker('build', '--tag', CUDA_IMAGE, VESPA_DIR, capture=False)
        return CUDA_IMAGE, device
    images = docker('image', 'ls', '--format', '{{.Repository}}:{{.Tag}}').splitlines()
    if BASE_IMAGE not in images:
        docker('pull', BASE_IMAGE, capture=False)
    return BASE_IMAGE, device


def wait_for(url, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return
        except (OSError, URLError):
            time.sleep(2)
    raise TimeoutError(f'Vespa did not become ready at {url}')


def deploy(port, model=None):
    url = f'http://127.0.0.1:{port}/application/v2/tenant/default/prepareandactivate'
    request = Request(url, data=application_zip(model), headers={'Content-Type': 'application/zip'}, method='POST')
    try:
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
    except HTTPError as error:
        raise ValueError(f'Vespa deployment failed: {error.read().decode()}') from error
    print(result.get('message', 'Application deployed'))
    with urlopen(f'http://127.0.0.1:{port}/application/v2/tenant/default/application/default', timeout=30) as response:
        return json.load(response)['generation']


def wait_for_generation(name, generation, timeout):
    docker('exec', name, 'vespa', 'status', 'deployment', '-t', 'local', str(generation),
           '--wait', str(timeout), capture=False)


def wait_for_search(port, timeout, profile='ltr_features'):
    query = urlencode({'yql': 'select * from ltr_review where false', 'hits': 0, 'ranking.profile': profile})
    url = f'http://127.0.0.1:{port}/search/?{query}'
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=5) as response:
                result = json.load(response)
            if 'errors' not in result.get('root', {}) and result['root'].get('coverage', {}).get('full'):
                return
        except (OSError, URLError, ValueError, KeyError):
            pass
        time.sleep(2)
    raise TimeoutError(f'Vespa review search did not become ready at {url}')


def wait_for_document_count(endpoint, expected, timeout=300):
    query = urlencode({'yql': 'select * from ltr_review where true', 'hits': 0})
    deadline = time.monotonic() + timeout
    count = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f'{endpoint}/search/?{query}', timeout=30) as response:
                root = json.load(response)['root']
            count = root['fields']['totalCount']
            if root.get('coverage', {}).get('full') and count == expected:
                return
            if count > expected:
                raise ValueError(f'Index has {count} reviews, expected {expected}')
        except (OSError, URLError, KeyError):
            pass
        time.sleep(2)
    raise TimeoutError(f'Expected {expected} searchable reviews; last count was {count}')


def verify_container(container, args, index, image, device):
    labels = container['Config'].get('Labels') or {}
    expected = {'competition2.project': str(ROOT), 'competition2.index': str(index),
                'competition2.image': image, 'competition2.device': device,
                'competition2.memory': args.memory or 'unlimited',
                'competition2.query_port': str(args.query_port),
                'competition2.deploy_port': str(args.deploy_port)}
    if any(labels.get(key, 'unlimited' if key == 'competition2.memory' else None) != value
           for key, value in expected.items()):
        raise ValueError(f'Container {args.name} has different settings; choose another name')


def start(args):
    docker('info')
    index = index_path(args.index_dir)
    image, device = image_for(args.device)
    existing = inspect_container(args.name)
    if existing:
        verify_container(existing, args, index, image, device)
        initialize_index(index, allow_application_change=True)
        if not existing['State']['Running']:
            ensure_index_stopped(index)
            docker('start', args.name, capture=False)
    else:
        initialize_index(index, allow_application_change=True)
        ensure_index_stopped(index)
        logs = ROOT / 'tmp/vespa/logs' / args.name
        logs.mkdir(parents=True, exist_ok=True)
        docker('run', '--rm', '--user', 'root', '--entrypoint', 'sh',
               '--volume', f'{index / "var"}:/data:z', '--volume', f'{logs}:/logs:z', image,
               '-c', 'chown -R vespa:vespa /data /logs')
        command = ['run', '--detach', '--name', args.name, '--hostname', 'vespa-container',
                   '--publish', f'127.0.0.1:{args.query_port}:8080',
                   '--publish', f'127.0.0.1:{args.deploy_port}:19071',
                   '--volume', f'{index / "var"}:/opt/vespa/var:z',
                   '--volume', f'{logs}:/opt/vespa/logs:z', '--pids-limit', '-1',
                   '--label', f'competition2.project={ROOT}', '--label', f'competition2.index={index}',
                   '--label', f'competition2.image={image}', '--label', f'competition2.device={device}',
                   '--label', f'competition2.memory={args.memory or "unlimited"}',
                   '--label', f'competition2.query_port={args.query_port}',
                   '--label', f'competition2.deploy_port={args.deploy_port}']
        if args.memory:
            command.extend(['--memory', args.memory])
        if device == 'cuda':
            command.extend(['--gpus', 'all'])
        docker(*command, image, capture=False)
    wait_for(f'http://127.0.0.1:{args.deploy_port}/state/v1/health', args.timeout)
    metadata_path = index / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    active_model = metadata.get('model_sha256')
    model = index / 'models' / f'{active_model}.json' if active_model else None
    if model:
        with model.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != active_model:
                raise ValueError('The active ranking model checksum does not match')
    generation = deploy(args.deploy_port, model)
    wait_for(f'http://127.0.0.1:{args.query_port}/state/v1/health', args.timeout)
    wait_for_generation(args.name, generation, args.timeout)
    wait_for_search(args.query_port, args.timeout, 'ltr_predict' if model else 'ltr_features')
    feed_path = index / 'feed.json'
    if feed_path.exists():
        feed = json.loads(feed_path.read_text())
        if feed['complete']:
            wait_for_document_count(f'http://127.0.0.1:{args.query_port}', feed['count'], args.timeout)
    metadata['application_sha256'] = application_hash()
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Vespa ready at http://127.0.0.1:{args.query_port} using {device}; index: {index}')


def deploy_model(args):
    from vespa.retrieval import FEATURES, RETRIEVAL_VERSION

    index = index_path(args.index_dir)
    initialize_index(index)
    container = managed_container(args.name)
    labels = container['Config']['Labels']
    if not container['State']['Running'] or labels['competition2.index'] != str(index):
        raise ValueError('The selected container must be running with the selected index')
    model = args.model.resolve()
    training = json.loads((model.parent / 'training.json').read_text())
    feed = json.loads((index / 'feed.json').read_text())
    if (not feed['complete'] or training['database_sha256'] != feed['database_sha256'] or
            training['index_id'] != feed['index_id'] or
            training['embeddings_sha256'] != feed['embeddings_sha256'] or
            training['application_sha256'] != application_hash(include_exp5=False) or
            training.get('retrieval_version') != RETRIEVAL_VERSION):
        raise ValueError('The model was not trained using this completed index')
    if json.loads(model.read_text())['feature_names'] != list(FEATURES):
        raise ValueError('The model features do not match the review ranking profile')
    with model.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    destination = index / 'models' / f'{digest}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copyfile(model, destination)
    generation = deploy(int(labels['competition2.deploy_port']), destination)
    wait_for_generation(args.name, generation, args.timeout)
    wait_for_search(int(labels['competition2.query_port']), args.timeout, 'ltr_predict')
    metadata_path = index / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['model_sha256'] = digest
    metadata['model_retrieval_version'] = RETRIEVAL_VERSION
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'LTR model deployed: {destination}')


def managed_container(name):
    container = inspect_container(name)
    if not container or (container['Config'].get('Labels') or {}).get('competition2.project') != str(ROOT):
        raise ValueError(f'No managed container named {name} for this project')
    return container


def stop(args):
    container = managed_container(args.name)
    if container['State']['Running']:
        docker('stop', '--timeout', str(args.timeout), args.name, capture=False)
    print(f'{args.name} is stopped')


def status(args):
    container = managed_container(args.name)
    labels = container['Config']['Labels']
    print(json.dumps({'name': args.name, 'status': container['State']['Status'],
                      'index': labels['competition2.index'], 'device': labels['competition2.device'],
                      'query_port': labels['competition2.query_port']}, indent=2))


def ensure_index_stopped(index):
    ids = docker('ps', '-q').splitlines()
    if not ids:
        return
    for container in json.loads(docker('inspect', *ids)):
        if any(mount['Source'] == str(index / 'var') for mount in container['Mounts']):
            raise ValueError(f"Stop container {container['Name']} before archiving its index")


def archive(args):
    index = index_path(args.index_dir)
    if not (index / 'metadata.json').is_file() or not (index / 'var').is_dir():
        raise ValueError(f'Index not found: {index}')
    initialize_index(index)
    ensure_index_stopped(index)
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / 'tmp').resolve()) or output.is_relative_to(index):
        raise ValueError('Archive output must be in tmp outside the index directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    image_for('cpu')
    members = ['metadata.json', 'var']
    volumes = ['--volume', f'{index}:/index:ro,z']
    feed_paths = [index / name for name in ('feed.json', 'business_feed.json') if (index / name).is_file()]
    if feed_paths:
        database = args.database.resolve()
        embeddings = args.embeddings.resolve()
        with database.open('rb') as source:
            database_sha = hashlib.file_digest(source, 'sha256').hexdigest()
        with (embeddings / 'manifest.json').open('rb') as source:
            embeddings_sha = hashlib.file_digest(source, 'sha256').hexdigest()
        for feed_path in feed_paths:
            feed = json.loads(feed_path.read_text())
            metadata = json.loads((index / 'metadata.json').read_text())
            if (database_sha != feed['database_sha256'] or embeddings_sha != feed['embeddings_sha256']
                    or feed['index_id'] != metadata['id']):
                raise ValueError('Database and embeddings must match the index')
        for filename in ('reviews.npy', 'categories.npy', 'user_sums.npy'):
            if not (embeddings / filename).is_file():
                raise ValueError(f'Embedding cache is missing {filename}')
        volumes += ['--volume', f'{database}:/bundle/database.sqlite3:ro,z',
                    '--volume', f'{embeddings}:/bundle/embeddings:ro,z']
        members.extend(path.name for path in feed_paths)
    if (index / 'models').is_dir():
        members.append('models')
    if feed_paths:
        members.extend(['-C', '/', 'bundle/database.sqlite3', 'bundle/embeddings'])
    with output.open('xb') as destination:
        subprocess.run(['docker', 'run', '--rm', '--user', 'root', '--entrypoint', 'tar',
                        *volumes, BASE_IMAGE,
                        '-C', '/index', '-czf', '-', *members],
                       stdout=destination, check=True)
    with output.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    checksum = output.with_name(output.name + '.sha256')
    with checksum.open('x') as destination:
        destination.write(f'{digest}  {output.name}\n')
    print(f'Archive: {output}\nChecksum: {checksum}')


def restore(args):
    index = index_path(args.index_dir)
    if index.exists():
        raise ValueError(f'Index directory already exists: {index}')
    source = args.archive.resolve()
    checksum = source.with_name(source.name + '.sha256')
    expected = checksum.read_text().split()[0]
    with source.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError('Archive checksum does not match')
    index.parent.mkdir(parents=True, exist_ok=True)
    staging = index.parent / f'.{index.name}-restore-{uuid4().hex}'
    staging.mkdir()
    with tarfile.open(source, 'r:gz') as tar:
        names = {member.name for member in tar.getmembers()}
        bundled = 'bundle/database.sqlite3' in names
        skip_database = skip_embeddings = False
        if bundled:
            feed_name = 'feed.json' if 'feed.json' in names else 'business_feed.json'
            feed_file = tar.extractfile(feed_name)
            if feed_file is None:
                raise ValueError('Archive contains assets without a feed checkpoint')
            feed = json.load(feed_file)
            database = index_path(args.database_output)
            embeddings = index_path(args.embeddings_output)
            if (database.is_relative_to(index) or embeddings.is_relative_to(index) or
                    database == embeddings or database.is_relative_to(embeddings) or
                    embeddings.is_relative_to(database)):
                raise ValueError('Index, database, and embedding destinations must be separate')
            if database.exists():
                with database.open('rb') as stream:
                    skip_database = hashlib.file_digest(stream, 'sha256').hexdigest() == feed['database_sha256']
                if not skip_database:
                    raise ValueError(f'Database already exists and differs: {database}')
            if embeddings.exists():
                with (embeddings / 'manifest.json').open('rb') as stream:
                    skip_embeddings = hashlib.file_digest(stream, 'sha256').hexdigest() == feed['embeddings_sha256']
                skip_embeddings = skip_embeddings and all((embeddings / name).is_file() for name in
                                                           ('categories.npy', 'reviews.npy', 'user_sums.npy'))
                if not skip_embeddings:
                    raise ValueError(f'Embedding directory already exists and differs: {embeddings}')
            members = [member for member in tar.getmembers()
                       if not (skip_database and member.name == 'bundle/database.sqlite3')
                       and not (skip_embeddings and (member.name == 'bundle/embeddings'
                                                     or member.name.startswith('bundle/embeddings/')))]
        else:
            members = tar.getmembers()
        tar.extractall(staging, members=members, filter='data')
    if not (staging / 'metadata.json').is_file() or not (staging / 'var').is_dir():
        raise ValueError('Archive does not contain Vespa state')
    initialize_index(staging)
    if bundled:
        metadata = json.loads((staging / 'metadata.json').read_text())
        if feed.get('index_id') != metadata['id']:
            raise ValueError('Archive feed checkpoint does not match the index')
        business_feed_path = staging / 'business_feed.json'
        if business_feed_path.exists():
            business_feed = json.loads(business_feed_path.read_text())
            if any(business_feed.get(key) != feed.get(key) for key in ('index_id', 'database_sha256', 'embeddings_sha256')):
                raise ValueError('Archived business feed does not match the index')
        database_source = database if skip_database else staging / 'bundle/database.sqlite3'
        embeddings_source = embeddings if skip_embeddings else staging / 'bundle/embeddings'
        with database_source.open('rb') as stream:
            database_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        with (embeddings_source / 'manifest.json').open('rb') as stream:
            embeddings_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        embedding_files = ('categories.npy', 'reviews.npy', 'user_sums.npy')
        if (database_sha != feed['database_sha256'] or embeddings_sha != feed['embeddings_sha256'] or
                not all((embeddings_source / name).is_file() for name in embedding_files)):
            raise ValueError('Archived database or embedding manifest does not match the index')
        if not skip_database:
            database.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staging / 'bundle/database.sqlite3', database)
        if not skip_embeddings:
            embeddings.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staging / 'bundle/embeddings', embeddings)
        bundle_dir = staging / 'bundle'
        if bundle_dir.exists() and not any(bundle_dir.iterdir()):
            bundle_dir.rmdir()
    staging.rename(index)
    print(f'Index restored to {index}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    start_parser = commands.add_parser('start')
    start_parser.add_argument('--name', default='competition2-vespa')
    start_parser.add_argument('--index-dir', type=Path, default=DEFAULT_INDEX)
    start_parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    start_parser.add_argument('--query-port', type=int, default=8080)
    start_parser.add_argument('--deploy-port', type=int, default=19071)
    start_parser.add_argument('--memory', help='Docker memory limit, for example 16g')
    start_parser.add_argument('--timeout', type=int, default=300)
    start_parser.set_defaults(func=start)
    for name, function in (('stop', stop), ('status', status)):
        subparser = commands.add_parser(name)
        subparser.add_argument('--name', default='competition2-vespa')
        if name == 'stop':
            subparser.add_argument('--timeout', type=int, default=300)
        subparser.set_defaults(func=function)
    model_parser = commands.add_parser('deploy-model')
    model_parser.add_argument('model', type=Path)
    model_parser.add_argument('--name', default='competition2-vespa')
    model_parser.add_argument('--index-dir', type=Path, default=DEFAULT_INDEX)
    model_parser.add_argument('--timeout', type=int, default=300)
    model_parser.set_defaults(func=deploy_model)
    archive_parser = commands.add_parser('archive')
    archive_parser.add_argument('--index-dir', type=Path, default=DEFAULT_INDEX)
    archive_parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    archive_parser.add_argument('--embeddings', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    default_name = f'index-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.tar.gz'
    archive_parser.add_argument('--output', type=Path, default=ROOT / 'tmp/vespa/archives' / default_name)
    archive_parser.set_defaults(func=archive)
    restore_parser = commands.add_parser('restore')
    restore_parser.add_argument('archive', type=Path)
    restore_parser.add_argument('--index-dir', type=Path, default=DEFAULT_INDEX)
    restore_parser.add_argument('--database-output', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    restore_parser.add_argument('--embeddings-output', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    restore_parser.set_defaults(func=restore)
    args = parser.parse_args()
    try:
        if args.command == 'status':
            args.func(args)
        else:
            lock_dir = ROOT / 'tmp/vespa'
            lock_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(lock_dir / 'setup.lock', timeout=0):
                args.func(args)
    except (ValueError, OSError, subprocess.CalledProcessError, TimeoutError, Timeout) as error:
        parser.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
