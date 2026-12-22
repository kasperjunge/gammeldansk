"""gd: the one command line entry point. Adapters are wired here.

- main.py: the argument parser and the command table.
- common.py: repo root, run stores, providers and config lookup.
- training.py: gd worker and gd experiment.
- orchestration.py: gd mac, kaggle, colab and orchestrate.
- views.py: gd board, status and dashboard.
- checkpoints.py: gd export, release and eval.
"""

from .main import main

__all__ = ["main"]
