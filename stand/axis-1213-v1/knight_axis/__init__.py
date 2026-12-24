"""One axis regressor per perception worker. The checkpoint name denotes the render dataset."""
from pathlib import Path
from .model import Predictor


def load(device):
    return Predictor(Path(__file__).with_name("old.pt"), device=device)
