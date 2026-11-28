"""Biased matrix factorization for rating prediction."""

import torch
from torch import nn


class RatingFactors(nn.Module):
    def __init__(self, users, businesses, dimensions, mean):
        super().__init__()
        self.user_vectors = nn.Embedding(users + 1, dimensions, padding_idx=0, sparse=True)
        self.business_vectors = nn.Embedding(businesses + 1, dimensions, padding_idx=0, sparse=True)
        self.user_bias = nn.Embedding(users + 1, 1, padding_idx=0, sparse=True)
        self.business_bias = nn.Embedding(businesses + 1, 1, padding_idx=0, sparse=True)
        self.register_buffer('mean', torch.tensor(float(mean), dtype=torch.float32))
        for vectors in (self.user_vectors, self.business_vectors):
            nn.init.normal_(vectors.weight, std=0.05)
            with torch.no_grad():
                vectors.weight[0].zero_()
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.business_bias.weight)

    def components(self, users, businesses):
        return (self.user_vectors(users), self.business_vectors(businesses),
                self.user_bias(users).squeeze(-1), self.business_bias(businesses).squeeze(-1))

    def forward(self, users, businesses):
        user, business, user_bias, business_bias = self.components(users, businesses)
        return self.mean + user_bias + business_bias + (user * business).sum(dim=-1)
