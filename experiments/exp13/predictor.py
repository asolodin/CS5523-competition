"""Fit EXP13 rating heads on training pairs and apply them to cached entity profiles."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch import nn

from src.evaluation import evaluate, read_rows
from src.mlp_prediction import target_features
from src.rating_mlp import input_vectors, load_cache

ROOT = Path(__file__).resolve().parents[2]
ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MODES = ('text', 'numeric', 'combined')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def read_profiles(directories):
    """Reuse a cached summary by original ID across compatible generation runs."""
    profiles = {'users': {}, 'businesses': {}}
    for directory in directories:
        for kind, group in profiles.items():
            for row in read_rows(directory / f'{kind}.jsonl'):
                group[row['entity_id']] = row
    return profiles


def encode_profiles(profiles, cache_dir):
    """Encode each entity once per collection and reuse its matrix on reruns."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared = {}
    encoder = None
    for kind, group in profiles.items():
        ids = sorted(group)
        texts = [group[key]['profile'] for key in ids]
        key = hashlib.sha256(json.dumps([REVISION, ids, texts]).encode()).hexdigest()
        out = cache_dir / f'{kind}-{key}.npy'
        if not out.is_file():
            if encoder is None:
                encoder = SentenceTransformer(ENCODER, revision=REVISION, device=DEVICE,
                    cache_folder=str(ROOT / 'tmp/artifacts/huggingface'), local_files_only=True)
            embeddings = encoder.encode(texts, batch_size=128, normalize_embeddings=True,
                                        show_progress_bar=False, convert_to_numpy=True)
            partial = out.with_suffix('.partial')
            with partial.open('wb') as dest:
                np.save(dest, embeddings.astype(np.float32, copy=False))
            partial.replace(out)
        prepared[kind] = ({entity: i for i, entity in enumerate(ids)}, np.load(out, mmap_mode='r'))
    return prepared


def pair_inputs(database, feature_cache, targets, profiles, embeddings, scaling=None):
    """Build profile vectors and pair-excluded history features; fit scaling on training rows."""
    needed = {'users': {r['user_id'] for r in targets}, 'businesses': {r['business_id'] for r in targets}}
    for kind, keys in needed.items():
        if keys - profiles[kind].keys():
            raise ValueError(f'Missing {len(keys - profiles[kind].keys())} {kind} profiles')
    _, arrays = load_cache(feature_cache)
    histories = target_features(database, targets)
    users = np.array([r['user'] for r in histories])
    businesses = np.array([r['business'] for r in histories])
    uh = np.array([r['user_history'] for r in histories], dtype=np.float32)
    bh = np.array([r['business_history'] for r in histories], dtype=np.float32)
    stars = arrays['business_stars'][businesses]
    static_users = arrays['user_vectors'][users]
    if scaling is None:
        raw = np.concatenate((static_users, uh, bh, stars), axis=1)
        mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = raw.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-8] = 1
        scaling = {'mean': mean.tolist(), 'scale': scale.tolist()}
    numeric = input_vectors(static_users, arrays['business_vectors'][businesses], uh, bh,
                            np.array(scaling['mean'], dtype=np.float32),
                            np.array(scaling['scale'], dtype=np.float32), stars)
    text = []
    for kind, field in (('users', 'user_id'), ('businesses', 'business_id')):
        lookup, matrix = embeddings[kind]
        text.append(matrix[[lookup[r[field]] for r in targets]])
    # Keep the baseline in rating units. Full user histograms come exclusively from training reviews.
    user_means = {k: np.average(np.arange(1, 6), weights=v['star_counts']) for k,v in profiles['users'].items()}
    means = np.array([user_means[r['user_id']] for r in targets], dtype=np.float32)
    baseline = np.where(stars[:, 1] == 0, 0.75 * means + 0.25 * stars[:, 0], means)
    return (np.concatenate(text, axis=1), numeric, baseline), scaling


def head(width):
    net = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def design(inputs, mode, label_mean):
    text, numeric, baseline = inputs
    if mode == 'text':
        return text, np.full(len(text), label_mean, dtype=np.float32)
    if mode == 'numeric':
        return numeric, baseline
    return np.concatenate((text, numeric), axis=1), baseline


def fit_heads(inputs, pairs, scaling, destination, epochs=8):
    """Each head predicts a residual using the same fixed training pairs and optimizer."""
    destination.mkdir(parents=True, exist_ok=True)
    y = np.array([r['stars'] for r in pairs], dtype=np.float32)
    for mode in MODES:
        rng = np.random.default_rng(42)
        torch.manual_seed(42)
        x, base = design(inputs, mode, float(y.mean()))
        net = head(x.shape[1]).to(DEVICE)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.01)
        residuals = y - base
        losses = []
        for epoch in range(epochs):
            order = rng.permutation(len(y))
            sse = 0.0
            for start in range(0, len(y), 512):
                idx = order[start:start + 512]
                target = torch.from_numpy(residuals[idx]).to(DEVICE)
                out = net(torch.from_numpy(x[idx]).to(DEVICE)).squeeze(1)
                loss = (out - target).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                sse += loss.item() * len(idx)
            losses.append((sse / len(y)) ** 0.5)
        checkpoint = {'mode': mode, 'width': x.shape[1], 'scaling': scaling, 'label_mean': float(y.mean()),
                      'state': net.cpu().state_dict(), 'training_pairs': len(y), 'epoch_rmse': losses,
                      'encoder': ENCODER, 'revision': REVISION, 'epochs': epochs}
        partial = destination / f'{mode}.partial'
        torch.save(checkpoint, partial)
        partial.replace(destination / f'{mode}.pt')


def predict_head(inputs, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    x, base = design(inputs, checkpoint['mode'], checkpoint['label_mean'])
    net = head(checkpoint['width']).to(DEVICE)
    net.load_state_dict(checkpoint['state'])
    net.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(x), 512):
            residual = net(torch.from_numpy(x[start:start+512]).to(DEVICE)).squeeze(1).cpu().numpy()
            output.extend(np.clip(base[start:start+512] + residual, 1, 5).tolist())
    return output


def predict_dataset(inputs, targets, checkpoints, destination, modes=MODES, labels=None):
    destination.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in modes:
        ratings = predict_head(inputs, checkpoints / f'{mode}.pt')
        rows = [{'user_id': r['user_id'], 'business_id': r['business_id'], 'stars': stars}
                for r, stars in zip(targets, ratings, strict=True)]
        partial = destination / f'{mode}.partial'
        with partial.open('w') as out:
            for row in rows:
                out.write(json.dumps(row) + '\n')
        partial.replace(destination / f'{mode}.jsonl')
        if labels is not None:
            results[mode] = evaluate(rows, labels)
    if results:
        (destination / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    return results
