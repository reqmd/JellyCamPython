"""Default training inputs with support for existing checkout-local datasets."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def dataset_dir(split):
    new = ROOT / "ml" / "data" / "data_for_nn" / split
    old = ROOT / "linux" / "data" / "data_for_nn" / split
    return str(old if not new.is_dir() and old.is_dir() else new)
