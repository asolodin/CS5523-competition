"""Pair model and ordinal contrastive objective for EXP10."""

import torch
from torch.nn import functional as F

from src.pair_model import PairModel


def ordinal_loss(vectors, ratings, temperature):
    if len(ratings) < 2:
        return vectors.sum() * 0
    vectors = F.normalize(vectors, dim=1)
    mask = torch.eye(len(ratings), dtype=torch.bool, device=ratings.device)
    similarity = (vectors @ vectors.T / temperature).masked_fill(mask, -1e9)
    weights = torch.exp(-torch.abs(ratings[:, None] - ratings[None, :])).masked_fill(mask, 0)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return -(weights * F.log_softmax(similarity, dim=1)).sum(dim=1).mean()
