"""Checks that Qualtrics surveys hold the items of annotation_master.xlsx, and that these are test messages.

1. The master: every message is one of the test messages (data/counterspeech_ablation/test_messages_460.json)
   and none is a dev message (the ablation's); counts per dataset and system.
2. Every survey (.qsf): each item block (question tags <item code>_PAIR) shows exactly the hate speech and
   counterspeech that the master has for that item code, and the items are those the master assigns to the file.

Surveys: the .qsf files given, e.g. the ones exported from Qualtrics (Survey > Tools > Import/Export >
Export survey), named or not after the file (the file is recognized from its items); by default the ones
written by build_qualtrics.py (qualtrics/prolific/*.qsf, qualtrics/internal/*.qsf).
Run from anywhere:
  python cs_human_eval/check_surveys.py
  python cs_human_eval/check_surveys.py path/to/exported_survey.qsf
  python cs_human_eval/check_surveys.py --campaign cs_human_eval/no_edos [surveys ...]   (another campaign)
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEST = ROOT / "data" / "counterspeech_ablation" / "test_messages_460.json"
DEV = ROOT / "data" / "cseval_glm-5.3-flash_relace_auto" / "ablation" / "qwen3-235b-a22b-2507" / "summary.json"
SOURCES = {"EDOS": "edos", "MTCo": "multiconan"}
STUDIES = ("prolific", "internal")


def as_html(text: str) -> str:
    """The text as build_qualtrics.py writes it in the question."""
    return html.escape(text.strip(), quote=False).replace("\n", "<br>")


def check_master(master: pd.DataFrame, name: str) -> bool:
    test = json.loads(TEST.read_text(encoding="utf-8"))["message_ids"]
    dev = json.loads(DEV.read_text(encoding="utf-8"))["message_ids"]
    ok = True
    print(f"Master {name}: {len(master)} counterspeech")
    for dataset, rows in master.groupby("dataset"):
        ids = set(rows.message_id)
        in_test, in_dev = len(ids & set(test[SOURCES[dataset]])), len(ids & set(dev[SOURCES[dataset]]))
        good = in_test == len(ids) and in_dev == 0
        ok &= good
        print(f"  {'OK ' if good else 'NO '} {dataset}: {len(ids)} messages, {in_test} in the test set, {in_dev} in the dev set")
    print("  systems:", master.system.value_counts().to_dict())
    return ok


def check_survey(path: Path, master: pd.DataFrame) -> bool:
    survey = json.loads(path.read_text(encoding="utf-8"))
    questions = {e["Payload"]["DataExportTag"]: e["Payload"]["QuestionText"]
                 for e in survey["SurveyElements"] if e["Element"] == "SQ"}
    codes = sorted(tag[:-len("_PAIR")] for tag in questions if re.fullmatch(r"CS\d+_PAIR", tag))
    items = master.set_index("item_code")
    unknown = [c for c in codes if c not in items.index]
    wrong = [c for c in codes if c in items.index and not (
        as_html(items.loc[c, "hateful_message"]) in questions[f"{c}_PAIR"]
        and as_html(items.loc[c, "counterspeech"]) in questions[f"{c}_PAIR"])]
    # the master file whose items these are
    files = {study: set(master.loc[master.item_code.isin(codes), f"{study}_file"]) for study in STUDIES}
    match = next(((study, name) for study, names in files.items() if len(names) == 1
                  for name in names if set(master.loc[master[f"{study}_file"] == name, "item_code"]) == set(codes)), None)
    ok = bool(codes) and not unknown and not wrong and match is not None
    name = survey["SurveyEntry"].get("SurveyName", "")
    print(f"  {'OK ' if ok else 'NO '} {path.name} ({name}): {len(codes)} items"
          + (f", file {match[1]}" if match else ", not the items of any master file")
          + (f", {len(unknown)} item codes not in the master" if unknown else "")
          + (f", {len(wrong)} items with other texts than the master: {wrong[:5]}" if wrong else ""))
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("surveys", nargs="*", type=Path, help="default: the campaign's qualtrics/*/*.qsf")
    parser.add_argument("--campaign", type=Path, default=HERE,
                        help="folder with annotation_master.xlsx (default: this folder, the first campaign)")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    master = pd.read_excel(campaign / "annotation_master.xlsx", sheet_name="items")
    paths = args.surveys or sorted((campaign / "qualtrics").glob("*/*.qsf"))
    ok = check_master(master, str(campaign / "annotation_master.xlsx"))
    print(f"Surveys ({len(paths)}):")
    for path in paths:
        ok &= check_survey(path, master)
    print("All checks passed." if ok else "SOME CHECKS FAILED.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
