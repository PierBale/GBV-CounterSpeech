"""Our Multi-Target CONAN dev/test split (no official split exists)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from unito_amazon.dataset_manager import splits
from unito_amazon.dataset_manager.loader import DatasetLoader


def frame(messages):
    return pd.DataFrame({"id": [f"multiconan-{i}" for i in range(len(messages))], "hate_speech": messages})


class SplitTests(unittest.TestCase):
    def test_messages_stay_together_and_sizes(self):
        messages = [f"message {i}" for i in range(50)]
        messages += [" message 3 ", "message 7", "message 7"]  # repeated messages (several references)
        assignment = splits.split_messages(frame(messages), dev_size=0.2, seed=42)
        by_message = {}
        for row_id, message in zip(frame(messages)["id"], messages):
            by_message.setdefault(message.strip(), set()).add(assignment[row_id])
        self.assertTrue(all(len(values) == 1 for values in by_message.values()))
        dev = sum(values == {"dev"} for values in by_message.values())
        self.assertEqual(dev, 10)  # 20% of the 50 unique messages
        self.assertEqual(assignment, splits.split_messages(frame(messages), dev_size=0.2, seed=42))
        self.assertNotEqual(assignment, splits.split_messages(frame(messages), dev_size=0.2, seed=7))

    def test_loader_reads_the_saved_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.json"
            with mock.patch.object(splits, "CONAN_SPLIT_PATH", path):
                content = splits.write_multiconan_split(path)
                self.assertEqual(splits.write_multiconan_split(path), content)  # idempotent
                dev = DatasetLoader.load_dataset("multiconan", split="dev", targets=["WOMEN"])
                test = DatasetLoader.load_dataset("multiconan", split="test", targets=["WOMEN"])
            full = DatasetLoader.load_dataset("multiconan", targets=["WOMEN"])
            self.assertEqual(len(dev) + len(test), len(full))
            self.assertFalse(set(dev["hate_speech"].str.strip()) & set(test["hate_speech"].str.strip()))
            self.assertEqual(set(dev["split"]), {"dev"})
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["counts"]["dev"]["rows"], len(dev))
            self.assertEqual(saved["counts"]["dev"]["messages"], dev["hate_speech"].str.strip().nunique())
        with self.assertRaises(ValueError):
            DatasetLoader.load_dataset("multiconan", split="train", targets=["WOMEN"])
        with self.assertRaises(ValueError):
            DatasetLoader.load_dataset("multiconan", split="dev")


if __name__ == "__main__":
    unittest.main()
