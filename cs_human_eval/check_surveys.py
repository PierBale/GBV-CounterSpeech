"""Checks that Qualtrics surveys hold the items of annotation_master.xlsx, and that these are test messages.

1. The master: every message is one of the test messages (data/counterspeech_ablation/test_messages_460.json)
   and none is a dev message (the ablation's); counts per dataset and system.
2. Every survey (.qsf): each item block (question tags <item code>_PAIR) shows exactly the hate speech and
   counterspeech that the master has for that item code, and the items are those the master assigns to the file.
3. Prolific and internal studies hold the same instances: the same item codes with the same hate speech and
   counterspeech texts in the surveys of both studies (all of the master's items: once across the Prolific
   surveys; once across the internal ones, or twice with expert annotators).
4. Expert internal study (the master has an "internal" sheet, one row per item and annotator): every item in 2
   surveys, every message with both systems in the same survey, the same number of shared items for every pair
   of surveys, the items in the fixed order of the file (no randomizer) and the two counterspeech of a message
   at least MIN_GAP positions apart, as Qualtrics will show them.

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
from itertools import combinations
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEST = ROOT / "data" / "counterspeech_ablation" / "test_messages_460.json"
DEV = ROOT / "data" / "cseval_glm-5.3-flash_relace_auto" / "ablation" / "qwen3-235b-a22b-2507" / "summary.json"
SOURCES = {"EDOS": "edos", "MTCo": "multiconan"}
STUDIES = ("prolific", "internal")
MIN_GAP = 6  # expert internal study: at least 5 items between the two counterspeech of a message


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


def survey_items(survey: dict) -> dict[str, str]:
    """item code -> text of its pair question (hate speech and counterspeech)."""
    questions = {e["Payload"]["DataExportTag"]: e["Payload"]["QuestionText"]
                 for e in survey["SurveyElements"] if e["Element"] == "SQ"}
    return {tag[:-len("_PAIR")]: text for tag, text in questions.items() if re.fullmatch(r"CS\d+_PAIR", tag)}


def shown_order(survey: dict) -> tuple[list[str], bool]:
    """The item codes in the order of the survey flow, and whether a randomizer reshuffles them."""
    blocks = {b["ID"]: b for b in next(e for e in survey["SurveyElements"] if e["Element"] == "BL")["Payload"].values()}
    flow = next(e for e in survey["SurveyElements"] if e["Element"] == "FL")["Payload"]["Flow"]
    nodes = [n for f in flow for n in ([f] if "ID" in f else f.get("Flow", []))]
    codes = [blocks[n["ID"]]["Description"].removeprefix("Item ") for n in nodes
             if "ID" in n and blocks[n["ID"]]["Description"].startswith("Item ")]
    return codes, any(f["Type"] == "BlockRandomizer" for f in flow)


def check_survey(path: Path, master: pd.DataFrame, assignment: dict[str, pd.DataFrame]) -> bool:
    survey = json.loads(path.read_text(encoding="utf-8"))
    pairs = survey_items(survey)
    questions = {f"{code}_PAIR": text for code, text in pairs.items()}
    codes = sorted(pairs)
    items = master.set_index("item_code")
    unknown = [c for c in codes if c not in items.index]
    wrong = [c for c in codes if c in items.index and not (
        as_html(items.loc[c, "hateful_message"]) in questions[f"{c}_PAIR"]
        and as_html(items.loc[c, "counterspeech"]) in questions[f"{c}_PAIR"])]
    # the master file whose items these are
    match = next(((study, name) for study, files in assignment.items() for name, part in files.groupby("file")
                  if set(part.item_code) == set(codes)), None)
    ok = bool(codes) and not unknown and not wrong and match is not None
    name = survey["SurveyEntry"].get("SurveyName", "")
    print(f"  {'OK ' if ok else 'NO '} {path.name} ({name}): {len(codes)} items"
          + (f", file {match[1]}" if match else ", not the items of any master file")
          + (f", {len(unknown)} item codes not in the master" if unknown else "")
          + (f", {len(wrong)} items with other texts than the master: {wrong[:5]}" if wrong else ""))
    return ok


def assignments(sheets: dict) -> tuple[dict[str, pd.DataFrame], bool]:
    """study -> (item_code, file, position) rows; expert: the internal study is the "internal" sheet."""
    master, expert = sheets["items"], "internal" in sheets
    result = {}
    for study in STUDIES:
        source = sheets["internal"] if expert and study == "internal" else master
        result[study] = source[["item_code", f"{study}_file", f"{study}_position"]].set_axis(
            ["item_code", "file", "position"], axis=1)
    return result, expert


def check_instances(paths: list[Path], master: pd.DataFrame, expert: bool) -> bool:
    """The Prolific and the internal surveys show the same items with the same texts, all of the master's."""
    shown = {study: [] for study in STUDIES}
    for path in paths:
        survey = json.loads(path.read_text(encoding="utf-8"))
        name = survey["SurveyEntry"].get("SurveyName", path.stem)
        study = next((s for s in STUDIES if s in path.parent.name or s.capitalize() in name), None)
        if study:
            shown[study] += list(survey_items(survey).items())
    if not all(shown.values()):
        print("  (instances: the surveys of both studies are needed)")
        return True
    texts = {study: dict(rows) for study, rows in shown.items()}
    counts = {study: pd.Series([code for code, _ in rows]).value_counts() for study, rows in shown.items()}
    repeated_same = all(len({t for c, t in rows if c == code}) == 1 for rows in shown.values() for code, _ in rows)
    same_codes = set(texts["prolific"]) == set(texts["internal"]) == set(master.item_code)
    same_texts = same_codes and all(texts["prolific"][c] == texts["internal"][c] for c in texts["prolific"])
    times = {"prolific": 1, "internal": 2 if expert else 1}
    right_counts = all((counts[s] == times[s]).all() for s in STUDIES)
    ok = same_codes and same_texts and repeated_same and right_counts
    print(f"  {'OK ' if ok else 'NO '} same instances in Prolific and internal: {len(texts['prolific'])} / "
          f"{len(texts['internal'])} items (master {len(master)}), same hate speech and counterspeech: {same_texts}; "
          f"each item {counts['prolific'].unique().tolist()} time(s) on Prolific, {counts['internal'].unique().tolist()} internal")
    return ok


def check_expert_design(paths: list[Path], master: pd.DataFrame, assignment: pd.DataFrame) -> bool:
    """The expert internal surveys as Qualtrics will show them (flow order, no randomizer)."""
    items = master.set_index("item_code")
    surveys, ok = {}, True
    for path in paths:
        survey = json.loads(path.read_text(encoding="utf-8"))
        codes, shuffled = shown_order(survey)
        name = next((n for n, part in assignment.groupby("file") if set(part.item_code) == set(codes)), None)
        if name is None:
            continue
        expected = assignment[assignment.file == name].sort_values("position").item_code.tolist()
        positions = {}
        for index, code in enumerate(codes):
            positions.setdefault(items.loc[code, "message_id"], []).append(index)
        gap = min(b - a for a, b in (sorted(p) for p in positions.values() if len(p) == 2)) if positions else 0
        good = (not shuffled and codes == expected and gap >= MIN_GAP
                and all(len(p) == 2 for p in positions.values()))  # both systems of every message
        ok &= good
        surveys[name] = set(codes)
        print(f"  {'OK ' if good else 'NO '} {path.name}: {len(codes)} items in the file's order"
              f"{' (but a randomizer reshuffles them)' if shuffled else ''}, both systems of each of "
              f"{len(positions)} messages, smallest gap {gap}")
    shared = {len(surveys[a] & surveys[b]) for a, b in combinations(sorted(surveys), 2)}
    good = len(surveys) == assignment.file.nunique() and len(shared) == 1
    print(f"  {'OK ' if good else 'NO '} {len(surveys)} expert surveys, items shared by every pair of surveys: {sorted(shared)}")
    return ok and good


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("surveys", nargs="*", type=Path, help="default: the campaign's qualtrics/*/*.qsf")
    parser.add_argument("--campaign", type=Path, default=HERE,
                        help="folder with annotation_master.xlsx (default: this folder, the first campaign)")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    sheets = pd.read_excel(campaign / "annotation_master.xlsx", sheet_name=None)
    master = sheets["items"]
    assignment, expert = assignments(sheets)
    paths = args.surveys or sorted((campaign / "qualtrics").glob("*/*.qsf"))
    ok = check_master(master, str(campaign / "annotation_master.xlsx"))
    print(f"Surveys ({len(paths)}):")
    for path in paths:
        ok &= check_survey(path, master, assignment)
    print("Instances:")
    ok &= check_instances(paths, master, expert)
    if expert:
        print("Expert internal study:")
        ok &= check_expert_design(paths, master, assignment["internal"])
    print("All checks passed." if ok else "SOME CHECKS FAILED.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
