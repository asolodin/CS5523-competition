"""Prepare the configured data stores and model weights."""

from src.setup_pipeline import main


if __name__ == '__main__':
    main(include_models=True)
