"""Lazy loading keeps offline rule and geometry tests independent of PyTorch."""
from pathlib import Path


def __getattr__(name):
    if name == "Predictor":
        from .model import Predictor
        return Predictor
    raise AttributeError(name)


def load(device):
    from .model import Predictor
    return Predictor(Path(__file__).with_name("old.pt"), device=device)
