"""User–business pair encoder and rating head."""

import torch
from torch import nn


class PairModel(nn.Module):
    def __init__(self, feature_width, users, businesses, vector_width=256, id_dropout=0.0):
        super().__init__()
        self.id_dropout = id_dropout
        self.user_vectors = nn.Embedding(users + 1, vector_width, padding_idx=0, sparse=True)
        self.business_vectors = nn.Embedding(businesses + 1, vector_width, padding_idx=0, sparse=True)
        self.user_bias = nn.Embedding(users + 1, 1, padding_idx=0, sparse=True)
        self.business_bias = nn.Embedding(businesses + 1, 1, padding_idx=0, sparse=True)
        for embedding in (self.user_vectors, self.business_vectors):
            nn.init.normal_(embedding.weight, std=0.05)
            with torch.no_grad():
                embedding.weight[0].zero_()
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.business_bias.weight)
        self.encoder = nn.Sequential(nn.Linear(feature_width + 2 * vector_width + 2, 512), nn.ReLU(),
                                     nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 256))
        self.rating_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, features, users, businesses):
        users, businesses = users + 1, businesses + 1
        user_vector, user_bias = self.user_vectors(users), self.user_bias(users)
        business_vector, business_bias = self.business_vectors(businesses), self.business_bias(businesses)
        if self.training and self.id_dropout:
            user_mask = (torch.rand((len(users), 1), device=features.device) >= self.id_dropout).to(features.dtype)
            business_mask = (torch.rand((len(users), 1), device=features.device) >= self.id_dropout).to(features.dtype)
            user_vector, user_bias = user_vector * user_mask, user_bias * user_mask
            business_vector, business_bias = business_vector * business_mask, business_bias * business_mask
        inputs = torch.cat((features, user_vector, user_bias, business_vector, business_bias), dim=1)
        pair = self.encoder(inputs)
        return pair, self.rating_head(pair).squeeze(-1)
