#!/usr/bin/env python3
"""Compute reusable training-review, user-profile, and business-category vectors."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HOME'] = str(ROOT / 'tmp/artifacts/huggingface')

import numpy as np
import torch
from filelock import FileLock
from sentence_transformers import SentenceTransformer


MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
WIDTH = 384


def database_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def save_manifest(path, metadata):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(metadata, indent=2) + '\n')
    temporary.replace(path)


def open_array(path, shape):
    if path.exists():
        array = np.lib.format.open_memmap(path, mode='r+')
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError(f'Embedding array has the wrong shape or type: {path}')
        return array
    return np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)


def normalized(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def embed_reviews(model, texts, batch_size):
    chunks = []
    sizes = []
    for text in texts:
        tokens = model.tokenizer.encode(text, add_special_tokens=False, verbose=False)
        pieces = [tokens[i:i + 126] for i in range(0, len(tokens), 126)] or [[]]
        sizes.append(len(pieces))
        chunks.extend(model.tokenizer.decode(piece, skip_special_tokens=True) for piece in pieces)
    encoded = model.encode(chunks, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    results = []
    offset = 0
    for size in sizes:
        results.append(normalized(encoded[offset:offset + size].mean(axis=0)))
        offset += size
    return np.asarray(results, dtype=np.float32)


def prepare(args):
    database = args.database.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    fingerprint = database_hash(database)
    connection = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
    review_count = connection.execute('SELECT coalesce(max(review_id_num), -1) + 1 FROM train_review').fetchone()[0]
    user_count = connection.execute('SELECT coalesce(max(user_id_num), -1) + 1 FROM users').fetchone()[0]
    business_count = connection.execute('SELECT coalesce(max(business_id_num), -1) + 1 FROM businesses').fetchone()[0]
    expected = {'database_sha256': fingerprint, 'model': MODEL, 'revision': REVISION,
                'width': WIDTH, 'review_count': review_count, 'user_count': user_count,
                'business_count': business_count}
    if manifest_path.exists():
        metadata = json.loads(manifest_path.read_text())
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError('Embedding cache does not match the database or model')
    else:
        if any(output.iterdir()):
            raise ValueError(f'Embedding directory is not empty: {output}')
        metadata = {**expected, 'last_business': -1, 'last_review': -1, 'complete': False}
        save_manifest(manifest_path, metadata)
    if metadata['complete']:
        print(f'Embedding cache is complete: {output}')
        return

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is not available to PyTorch')
    model = SentenceTransformer(MODEL, revision=REVISION, device=device,
                                cache_folder=str(ROOT / 'tmp/artifacts/huggingface'))
    categories = open_array(output / 'categories.npy', (business_count, WIDTH))
    reviews = open_array(output / 'reviews.npy', (review_count, WIDTH))
    print(f'Computing embeddings on {device}, batch size {args.batch_size}', flush=True)

    cursor = connection.execute('SELECT business_id_num, categories FROM businesses WHERE business_id_num > ? ORDER BY business_id_num',
                                (metadata['last_business'],))
    while rows := cursor.fetchmany(args.batch_size):
        present = [(number, text) for number, text in rows if text and text.strip()]
        if present:
            vectors = model.encode([text for _, text in present], batch_size=args.batch_size,
                                   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            for (number, _), vector in zip(present, vectors, strict=True):
                categories[number] = vector
        categories.flush()
        metadata['last_business'] = rows[-1][0]
        save_manifest(manifest_path, metadata)
    print('Business categories complete', flush=True)

    cursor = connection.execute('SELECT review_id_num, text FROM train_review WHERE review_id_num > ? ORDER BY review_id_num',
                                (metadata['last_review'],))
    while rows := cursor.fetchmany(args.batch_size):
        vectors = embed_reviews(model, [text for _, text in rows], args.batch_size)
        for (number, _), vector in zip(rows, vectors, strict=True):
            reviews[number] = vector
        reviews.flush()
        metadata['last_review'] = rows[-1][0]
        save_manifest(manifest_path, metadata)
        if metadata['last_review'] % 10000 < len(rows):
            print(f"Review embeddings: {metadata['last_review'] + 1:,}/{review_count:,}", flush=True)

    sums = np.zeros((user_count, WIDTH), dtype=np.float32)
    cursor = connection.execute('SELECT user_id_num, review_id_num FROM train_review ORDER BY review_id_num')
    while rows := cursor.fetchmany(4096):
        users, ids = zip(*rows, strict=True)
        np.add.at(sums, np.asarray(users), reviews[np.asarray(ids)])
    np.save(output / 'user_sums.npy', sums)
    metadata['complete'] = True
    save_manifest(manifest_path, metadata)
    connection.close()
    print(f'Embedding cache complete: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/data/vespa/embeddings')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output.resolve()) + '.lock', timeout=0):
        prepare(args)


if __name__ == '__main__':
    main()
