"""Default training inputs with support for existing checkout-local datasets."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# Keep direct script invocation (python ml/train.py) working.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def dataset_dir(split):
    new = ROOT / "ml" / "data" / "data_for_nn" / split
    old = ROOT / "linux" / "data" / "data_for_nn" / split
    return str(old if not new.is_dir() and old.is_dir() else new)
