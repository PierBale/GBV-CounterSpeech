"""Our dev/test split of Multi-Target CONAN, target WOMEN: the dataset has no official split.

The unique hateful messages (text stripped, as in sampling.py) are split 20% dev / 80% test
with scikit-learn's train_test_split, seed 42. A message keeps all its reference
counter-narratives in the same split. The split is written once to SPLIT_PATH and read
from there, so it does not change if the code or the libraries do.

Create it from src:
  python -m unito_amazon.dataset_manager.splits
"""

import json

import pandas as pd

from unito_amazon.dataset_manager.config import CONAN_SPLIT_PATH

SPLIT_TARGET = "WOMEN"
DEV_SIZE = 0.2
SEED = 42


def split_messages(frame: pd.DataFrame, dev_size: float = DEV_SIZE, seed: int = SEED) -> dict[str, str]:
    """Row id -> "dev" or "test"; rows with the same (stripped) hateful message share the split."""
    from sklearn.model_selection import train_test_split

    frame = frame.sort_values("id", kind="stable")
    keys = frame["hate_speech"].astype(str).str.strip()
    messages = list(dict.fromkeys(keys))  # unique, in id order
    dev, _ = train_test_split(messages, train_size=dev_size, random_state=seed, shuffle=True)
    dev = set(dev)
    return {row_id: "dev" if key in dev else "test" for row_id, key in zip(frame["id"], keys)}


def write_multiconan_split(path=None, dev_size: float = DEV_SIZE, seed: int = SEED) -> dict:
    from unito_amazon.dataset_manager.loader import DatasetLoader

    path = path or CONAN_SPLIT_PATH
    frame = DatasetLoader.load_conan(targets=[SPLIT_TARGET])
    assignment = split_messages(frame, dev_size, seed)
    keys = dict(zip(frame["id"], frame["hate_speech"].astype(str).str.strip()))
    content = {
        "dataset": "Multi-Target CONAN",
        "target": SPLIT_TARGET,
        "unit": "unique hateful message (stripped text); all its reference counter-narratives in the same split",
        "method": "sklearn.model_selection.train_test_split",
        "dev_size": dev_size,
        "seed": seed,
        "counts": {
            split: {"messages": len({keys[i] for i, s in assignment.items() if s == split}),
                    "rows": sum(s == split for s in assignment.values())}
            for split in ("dev", "test")
        },
        "splits": {split: sorted((i for i, s in assignment.items() if s == split),
                                 key=lambda i: int(i.rsplit("-", 1)[1]))
                   for split in ("dev", "test")},
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing["splits"] != content["splits"]:
            raise ValueError(f"{path} exists with a different split; delete it to recreate it.")
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return content


def load_multiconan_split(path=None) -> dict[str, str]:
    """Row id -> split, from the saved file."""
    path = path or CONAN_SPLIT_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: create it with `python -m unito_amazon.dataset_manager.splits` (from src).")
    content = json.loads(path.read_text(encoding="utf-8"))
    return {row_id: split for split, ids in content["splits"].items() for row_id in ids}


if __name__ == "__main__":
    written = write_multiconan_split()
    print(f"{CONAN_SPLIT_PATH}: {written['counts']}")
