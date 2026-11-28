"""EXP3 train entry point."""

from src.rating_mlp import (
    ROOT, RatingMLP, cache_batch, input_vectors, load_cache, main, normalization, numeric_features, train,
)


if __name__ == '__main__':
    main()
