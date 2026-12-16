"""Do the hateful messages of the competitors (cs_competitors/) fall in our Multi-Target CONAN dev or test set?

Our MTCo messages: the WOMEN hate speech of Multitarget-CONAN.json, one id (multiconan-<row>) per distinct
text; dev = the 100 messages of the ablation table (message_ids of the judge's summary.json), test = the
460 of data/counterspeech_ablation/test_messages_460.json. A competitor message is matched on its text
(lowercase, quotes unified, whitespace collapsed): the same hate speech can sit on several CONAN rows.
  Bonaldi  ML-MTCONAN-KN train / dev / test (EN, ES, EU, IT): matched through MTCONAN_ID (the row of
           Multitarget-CONAN.json, the same for the four languages), so the translations count too.
  Russo    TrenTeam runs: the ids of the Bonaldi test set (ES004, ...).
  Wilk     Wilk.csv: matched on the hate_speech text.
Writes cs_competitors/overlap.json, overlap.md and overlap_items.csv (every competitor item matched).

Run from cs_competitors:  python cs_competitors_overlap.py
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from unito_amazon.dataset_manager.loader import CONAN_DATASET_PATH  # noqa: E402
COMPETITORS = ROOT / "cs_competitors"
DEV = ROOT / "data" / "cseval_glm-5.3-flash_relace_auto" / "ablation" / "qwen3-235b-a22b-2507" / "summary.json"
TEST = ROOT / "data" / "counterspeech_ablation" / "test_messages_460.json"
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


def normalize(text) -> str:
    return re.sub(r"\s+", " ", str(text).translate(QUOTES)).strip().lower()


def our_messages(dev_path: Path, test_path: Path) -> tuple[pd.DataFrame, dict]:
    """Multitarget-CONAN rows and normalized hate speech -> [(our id, our split)]: a few of our messages
    differ only in case or spacing, so one text can be several messages (even one dev and one test)."""
    conan = pd.read_json(CONAN_DATASET_PATH, orient="index")
    dev = set(json.loads(dev_path.read_text(encoding="utf-8"))["message_ids"]["multiconan"])
    test = set(json.loads(test_path.read_text(encoding="utf-8"))["message_ids"]["multiconan"])
    ours = {}
    for row, text in conan["HATE_SPEECH"].items():
        message = f"multiconan-{row}"
        split = "dev" if message in dev else "test" if message in test else None
        if split:
            ours.setdefault(normalize(text), []).append((message, split))
    found = {split: sum(s == split for matches in ours.values() for _, s in matches) for split in ("dev", "test")}
    assert found == {"dev": len(dev), "test": len(test)}, f"our messages not all found in CONAN: {found}"
    return conan, ours


def competitor_items(conan: pd.DataFrame) -> list[dict]:
    """One record per competitor item: competitor, split, language, hate speech (English text of CONAN)."""
    items = []
    bonaldi = {}
    for split in ("train", "dev", "test"):
        frame = pd.read_csv(COMPETITORS / "Bonaldi" / f"{split}.csv")
        for r in frame.itertuples():
            record = {"competitor": "Bonaldi", "split": split, "language": r.LANG, "item_id": r.ID,
                      "mtconan_id": int(r.MTCONAN_ID), "target": r.TARGET,
                      "hate_speech_en": conan.loc[int(r.MTCONAN_ID), "HATE_SPEECH"]}
            items.append(record)
            bonaldi[r.ID] = record
    for path in sorted((COMPETITORS / "Russo").glob("*.csv")):
        run = path.stem.split("-")[1]
        for item_id in pd.read_csv(path, encoding="utf-8")["ID"]:
            source = bonaldi[item_id]
            items.append({**source, "competitor": f"Russo ({run})", "split": "test"})
    csv.field_size_limit(10**9)
    with (COMPETITORS / "Wilk" / "Wilk.csv").open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream)):
            items.append({"competitor": "Wilk", "split": "all", "language": "EN", "item_id": number,
                          "mtconan_id": None, "target": None, "hate_speech_en": row["hate_speech"]})
    return items


def splits_of(text: str, ours: dict) -> set:
    return {split for _, split in ours.get(normalize(text), [])}


def summarize(items: list[dict], ours: dict) -> list[dict]:
    """Per competitor and split: items, distinct hate speech, and how many of them (and of the items) are
    one of our dev / test messages (a text on both a dev and a test message counts in both)."""
    rows = []
    groups = {}
    for item in items:
        groups.setdefault((item["competitor"], item["split"]), []).append(item)
        if item["split"] != "all":
            groups.setdefault((item["competitor"], "all splits"), []).append(item)
    for (competitor, split), group in groups.items():
        texts = {normalize(i["hate_speech_en"]) for i in group}
        rows.append({"competitor": competitor, "split": split, "items": len(group), "distinct_hate_speech": len(texts),
                     **{f"in_our_{s}": sum(s in splits_of(t, ours) for t in texts) for s in ("dev", "test")},
                     **{f"items_in_our_{s}": sum(s in splits_of(i["hate_speech_en"], ours) for i in group)
                        for s in ("dev", "test")}})
    return rows


def markdown(rows: list[dict], ours: dict) -> str:
    dev = sum(s == "dev" for matches in ours.values() for _, s in matches)
    test = sum(s == "test" for matches in ours.values() for _, s in matches)
    lines = ["# Competitor hate speech vs our MTCo dev / test", "",
             f"Our MTCo (WOMEN): dev {dev} messages (ablation), test {test}. Match on the normalized hate-speech text "
             "(Bonaldi and Russo through MTCONAN_ID, so every language counts).", "",
             "| Competitor | Split | Items | Distinct HS | HS in our dev | HS in our test | Items on our dev HS | Items on our test HS |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['competitor']} | {r['split']} | {r['items']} | {r['distinct_hate_speech']} | {r['in_our_dev']} | "
                     f"{r['in_our_test']} | {r['items_in_our_dev']} | {r['items_in_our_test']} |")
    return "\n".join(lines + [""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dev", type=Path, default=DEV, help="summary.json whose message_ids are the dev messages")
    parser.add_argument("--test", type=Path, default=TEST)
    args = parser.parse_args()
    conan, ours = our_messages(args.dev, args.test)
    items = competitor_items(conan)
    rows = summarize(items, ours)
    (COMPETITORS / "overlap.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (COMPETITORS / "overlap.md").write_text(markdown(rows, ours), encoding="utf-8")
    matched = [{**{k: v for k, v in i.items() if k != "hate_speech_en"}, "our_id": message, "our_split": split,
                "hate_speech_en": i["hate_speech_en"]}
               for i in items for message, split in ours.get(normalize(i["hate_speech_en"]), [])]
    pd.DataFrame(matched).to_csv(COMPETITORS / "overlap_items.csv", index=False)
    print(f"Written {COMPETITORS / 'overlap.md'}, overlap.json and overlap_items.csv ({len(matched)} matched items)")


if __name__ == "__main__":
    main()
