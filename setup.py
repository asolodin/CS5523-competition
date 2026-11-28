from pathlib import Path

from setuptools import setup

metadata_dir = Path(__file__).resolve().parent / 'tmp' / 'artifacts' / 'package-metadata'
metadata_dir.mkdir(parents=True, exist_ok=True)
setup(options={'egg_info': {'egg_base': str(metadata_dir)}})
