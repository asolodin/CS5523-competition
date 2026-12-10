"""Prepare the configured local data stores."""

from src.setup_pipeline import main


if __name__ == '__main__':
    main(include_models=False)
