#!/usr/bin/env python3
"""Download and verify a publicly shared Vespa index archive from Google Drive."""

import argparse
import hashlib
from pathlib import Path
from uuid import uuid4

import requests


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ID = '1aKJQJ_4MdPwIIOhifb97CvuwPP74UiOG'
CHECKSUM_ID = '1tqUtSlkKg7BYXImYiuA0jX3fRVJ_skg7'


def response(file_id):
    result = requests.get('https://drive.usercontent.google.com/download',
                          params={'id': file_id, 'export': 'download', 'confirm': 't'},
                          stream=True, timeout=(10, 120))
    result.raise_for_status()
    if 'attachment' not in result.headers.get('Content-Disposition', '').lower():
        raise ValueError('Google Drive did not return a downloadable file')
    return result


def download(archive_id, checksum_id, output):
    output.mkdir(parents=True, exist_ok=True)
    with response(checksum_id) as source:
        checksum = source.content.decode('ascii')
    digest, filename = checksum.strip().split(maxsplit=1)
    if len(digest) != 64 or Path(filename).name != filename:
        raise ValueError('Invalid archive checksum file')
    archive = output / filename
    checksum_path = output / f'{filename}.sha256'
    if archive.exists():
        with archive.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
                raise ValueError(f'Existing archive does not match the checksum: {archive}')
    else:
        partial = output / f'.{filename}.{uuid4().hex}.part'
        hasher = hashlib.sha256()
        with response(archive_id) as source, partial.open('xb') as destination:
            for chunk in source.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    destination.write(chunk)
                    hasher.update(chunk)
        if hasher.hexdigest() != digest:
            raise ValueError(f'Download checksum mismatch; partial file retained at {partial}')
        partial.rename(archive)
    checksum_path.write_text(checksum)
    print(f'Archive: {archive}\nChecksum: {checksum_path}')
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-id', default=ARCHIVE_ID, help='Google Drive file ID')
    parser.add_argument('--checksum-id', default=CHECKSUM_ID, help='Google Drive checksum file ID')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/vespa/downloads')
    args = parser.parse_args()
    download(args.archive_id, args.checksum_id, args.output)


if __name__ == '__main__':
    main()
