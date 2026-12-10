"""Feature-aware model weights for EXP4."""
import numpy as np
import torch
from torch import nn


class Selector(nn.Module):
    def __init__(self, feature_width, model_count=3):
        super().__init__()
        # The network receives the pair's features and all base predictions, and emits one logit per model.
        self.net = nn.Sequential(nn.Linear(feature_width + model_count, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64),
                                 nn.ReLU(), nn.Linear(64, model_count))

    def forward(self, features, predictions):
        # Softmax makes the model weights nonnegative and ensures they sum to one for each pair.
        weights = torch.softmax(self.net(torch.cat((features, predictions), dim=1)), dim=1)
        # The rating is a weighted average of the fixed base predictions; also return weights for diagnostics.
        return (weights * predictions).sum(dim=1), weights


def predict(model, features, bases, device, batch_size=1024):
    predictions, weights = [], []
    # Inference needs no gradients; batching limits the amount of data sent to the device at once.
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            x = torch.from_numpy(features[start:start + batch_size]).to(device)
            base = torch.from_numpy(bases[start:start + batch_size]).to(device)
            rating, weight = model(x, base)
            predictions.extend(rating.cpu().tolist())
            weights.extend(weight.cpu().tolist())
    return np.asarray(predictions), np.asarray(weights)


def train(features, bases, labels, indices, epochs, device, seed=42, dev=None, patience=8,
          batch_size=512, learning_rate=0.001):
    # Seed both the model initialization and the shuffled training batches.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Selector(features.shape[1], bases.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best, best_epoch, history = float('inf'), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(indices)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            x = torch.from_numpy(features[batch]).to(device)
            predictions = torch.from_numpy(bases[batch]).to(device)
            targets = torch.from_numpy(labels[batch]).to(device)
            rating, _ = model(x, predictions)
            # Optimize batch RMSE; the small constant keeps the square-root gradient well behaved near zero.
            loss = torch.sqrt((rating - targets).square().mean() + 1e-8)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        # Use the internal holdout only to choose an epoch; the caller later refits on all training examples.
        if dev is not None:
            predicted, _ = predict(model, features[dev], bases[dev], device)
            score = float(np.sqrt(np.mean(np.square(predicted - labels[dev]))))
            history.append(score)
            if score < best:
                best, best_epoch = score, epoch
            # Stop after the requested number of epochs without an improvement.
            elif epoch - best_epoch >= patience:
                break
    return model, best_epoch, best, history
