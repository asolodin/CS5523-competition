# Project setup

Create an isolated Python environment in the project root and install the dependencies.

```bash
/usr/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The requirements install this project in editable mode, so imports resolve when scripts are run directly. Select `.venv/bin/python` as the project interpreter in PyCharm. Use that interpreter to run the scripts and tests.

```bash
.venv/bin/python -m unittest discover -s test
```

The PyTorch package supports NVIDIA CUDA. EXP3 automatically uses the CPU when CUDA is unavailable.
