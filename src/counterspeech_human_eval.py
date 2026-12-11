"""Excel files for the pairwise human evaluation of two systems (run from src after the generate stage).

  python counterspeech_human_eval.py [--output-dir ../data/counterspeech_v4] [--per-dataset 25]
  python counterspeech_human_eval.py --results ../data/counterspeech_v4/human_eval/rag_vs_card_rag_Marta.xlsx
  python counterspeech_human_eval.py --generations ../data/counterspeech_v5/openrouter/qwen__qwen3-235b-a22b-2507__parasail/generations.jsonl [--per-dataset 25]

For each comparison in COMPARISONS writes to <output dir>/human_eval/:
  <name>.xlsx      the file for the annotators, one sheet per dataset (EDOS, MultiCONAN; ids E01...,
                   M01...): id, hate speech, CS1, CS2, the question "Which is the best? A, B, Tie"
                   (A = CS1, B = CS2), and three comment columns
  <name>_key.csv   the key, to keep locally (not for the annotators): for every id the dataset,
                   the message id and the system shown as CS1 and as CS2

The same messages for every comparison: per-dataset random sample (seed 42) of the experiment
subset. Rows are shuffled within each dataset; which system is CS1 is random per row, balanced
within each dataset (half of the rows each, one more for one system when the count is odd). A comparison whose generations are missing is skipped.

--generations PATH: one workbook for the generations in PATH (e.g. those of an OpenRouter model), with
the first --per-dataset messages per dataset of the experiment sample (seed 42; the same messages as a
sample of that size), the same in every sheet, written to <folder of PATH>/human_eval/pairwise_evaluation.xlsx (+ _key.csv): a first
sheet "Guidelines" left empty, then one sheet per dataset and comparison in OPENROUTER_COMPARISONS,
named {dataset}_{system_a}_{system_b} (EDOS / MTCo; e.g. EDOS_RAG_Card-RAG), with the columns above
and one more answer: "Which is the best? A, B, Tie, Neither" (Tie: equally good; Neither: neither is good).
Ids (E01..., M01...) repeat across sheets: the key also has the sheet. Sheet names (at most 31
characters in Excel): +EDOS = the EDOS label steers retrieval, +G = the EDOS category is also in the
generation prompt.
"""

import argparse
import csv
import dataclasses
import random
from collections import defaultdict
from pathlib import Path

from unito_amazon.card_creation.io import read_jsonl
from unito_amazon.counterspeech_experiment.config import PROJECT_ROOT, ExperimentConfig

COMPARISONS = {
    "rag_vs_card_rag": ("rag", "card_rag"),
    "card_rag_label_vs_rag_label_query": ("card_rag_label", "rag_label_query"),
}
DATASETS = ("edos", "multiconan")
SHEETS = {"edos": "EDOS", "multiconan": "MultiCONAN"}  # one sheet per dataset; ids start with its initial
ID_PREFIX = {"edos": "E", "multiconan": "M"}
# --generations workbook: the RAG system first in the sheet name.
OPENROUTER_COMPARISONS = (("rag", "card_rag"), ("rag_label_query", "card_rag_label"),
                          ("rag_label_query_gen", "card_rag_label_gen"))
SHEET_DATASETS = {"edos": "EDOS", "multiconan": "MTCo"}
SHEET_SYSTEMS = {"rag": "RAG", "card_rag": "Card-RAG", "rag_label_query": "RAG+EDOS", "card_rag_label": "Card-RAG+EDOS",
                 "rag_label_query_gen": "RAG+EDOS+G", "card_rag_label_gen": "Card-RAG+EDOS+G"}
GUIDELINES_SHEET = "Guidelines"
SEED = 42
ANSWERS = ("A", "B", "Tie")  # v4 workbooks
ANSWERS_NEITHER = ("A", "B", "Tie", "Neither")  # --generations workbooks: Neither = no answer is good
ANSWER_MEANING = {"A": "A = CS1", "B": "B = CS2", "Tie": "Tie = equally good",
                  "Neither": "Neither = neither is good"}


def headers(answers: tuple[str, ...]) -> tuple[str, ...]:
    return ("id", "hate speech", "CS1", "CS2", "Which is the best? " + ", ".join(answers),
            "commento CS1", "commento CS2", "commento generale")


HEADERS = headers(ANSWERS)
WIDTHS = (8, 45, 55, 55, 16, 30, 30, 30)
FONT = "Arial"


def sample_messages(generations: dict, per_dataset: int) -> list[tuple[str, str]]:
    """(dataset, message id): the same messages for every comparison."""
    chosen = []
    for source in DATASETS:
        ids = sorted(message_id for (src, message_id) in generations if src == source)
        if len(ids) < per_dataset:
            raise ValueError(f"Only {len(ids)} messages for {source}.")
        chosen += [(source, message_id) for message_id in random.Random(f"{SEED}|{source}").sample(ids, per_dataset)]
    return chosen


def sheet_rows(seed: str, source: str, systems: tuple[str, str], message_ids: list[str], generations: dict,
               sheet: str) -> list[dict]:
    """Rows of one sheet: messages shuffled, ids E01... / M01..., and each system shown as CS1 in half
    of the rows (one more for one of the two when the count is odd), at random."""
    rng = random.Random(seed)
    order = list(message_ids)
    rng.shuffle(order)
    flips = [i % 2 == 1 for i in range(len(order))]
    rng.shuffle(flips)
    rows = []
    for number, (message_id, flip) in enumerate(zip(order, flips), start=1):
        records = generations[(source, message_id)]
        first, second = (systems[1], systems[0]) if flip else systems
        rows.append({"sheet": sheet, "id": f"{ID_PREFIX[source]}{number:02d}", "dataset": source,
                     "message_id": message_id, "hate speech": " ".join(records[first]["hateful_message"].split()),
                     "CS1": records[first]["generated_counter_speech"].strip(), "CS1 system": first,
                     "CS2": records[second]["generated_counter_speech"].strip(), "CS2 system": second})
    return rows


def build_rows(name: str, systems: tuple[str, str], messages: list, generations: dict) -> list[dict]:
    """One sheet per dataset (SHEETS)."""
    return [row for source in DATASETS
            for row in sheet_rows(f"{SEED}|{name}|{source}", source, systems,
                                  [message_id for src, message_id in messages if src == source],
                                  generations, SHEETS[source])]


def write_workbook(path: Path, rows: list[dict], sheets: list[str], guidelines: bool = False,
                   answers: tuple[str, ...] = ANSWERS) -> None:
    """One sheet per name in `sheets` with its rows (row["sheet"]); first an empty "Guidelines"
    sheet if `guidelines`; the question offers `answers` (drop-down list)."""
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    header_font = Font(name=FONT, bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="2F4F6F")
    body_font = Font(name=FONT, size=10)
    input_fill = PatternFill("solid", fgColor="FFF6CC")  # cells the annotators fill in
    border = Border(*(Side(style="thin", color="D0D0D0"),) * 4)
    wrap = Alignment(wrap_text=True, vertical="top")

    workbook = Workbook()
    workbook.remove(workbook.active)
    if guidelines:
        workbook.create_sheet(GUIDELINES_SHEET)
    for name in sheets:
        sheet_rows = [row for row in rows if row["sheet"] == name]
        if not sheet_rows:
            continue
        sheet = workbook.create_sheet(name)
        sheet.append(headers(answers))
        for column, width in enumerate(WIDTHS, start=1):
            cell = sheet.cell(row=1, column=column)
            cell.font, cell.fill, cell.border = header_font, header_fill, border
            cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
            sheet.column_dimensions[cell.column_letter].width = width
        sheet.cell(row=1, column=5).comment = Comment(
            ", ".join(ANSWER_MEANING[answer] for answer in answers) + ". Choose from the list.", "instructions")
        for row in sheet_rows:
            sheet.append([row["id"], row["hate speech"], row["CS1"], row["CS2"], None, None, None, None])
        for row_cells in sheet.iter_rows(min_row=2, max_row=len(sheet_rows) + 1):
            for cell in row_cells:
                cell.font, cell.border, cell.alignment = body_font, border, wrap
                if cell.column >= 5:
                    cell.fill = input_fill
            row_cells[4].alignment = Alignment(horizontal="center", vertical="top")
        choice = DataValidation(type="list", formula1=f'"{",".join(answers)}"', allow_blank=True,
                                showErrorMessage=True, errorTitle="Invalid answer",
                                error="Choose " + ", ".join(answers[:-1]) + f" or {answers[-1]} (A = CS1, B = CS2).")
        sheet.add_data_validation(choice)
        choice.add(f"E2:E{len(sheet_rows) + 1}")
        sheet.freeze_panes = "B2"
        sheet.row_dimensions[1].height = 32
    workbook.save(path)


def read_annotations(path: Path, key_path: Path) -> tuple[list[dict], list[str]]:
    """The annotated workbook joined with its key: one record per answered id with the preferred
    system, and the ids left unanswered. Sheets without the evaluation columns (e.g. the
    "Export Summary" that Numbers adds when exporting to Excel, or the Guidelines) are ignored."""
    from openpyxl import load_workbook

    # Keys with a "sheet" column (--generations workbooks): ids repeat across sheets.
    key = {(row.get("sheet"), row["id"]): row for row in csv.DictReader(key_path.open(encoding="utf-8"))}
    by_sheet = any(sheet is not None for sheet, _ in key)
    workbook = load_workbook(path, read_only=True, data_only=True)
    records, unanswered, seen = [], [], set()
    for sheet in workbook.worksheets:
        rows = sheet.iter_rows(values_only=True)
        header = [str(value).strip() if value is not None else "" for value in next(rows, ())]
        # Only the first five columns: the comment headers may be in Italian or English.
        if not any(header[:5] == list(headers(answers))[:5] for answers in (ANSWERS, ANSWERS_NEITHER)):
            continue
        for values in rows:
            if values[0] is None:
                continue
            item_id = (sheet.title if by_sheet else None, str(values[0]).strip())
            item = key[item_id]
            seen.add(item_id)
            answer = str(values[4] or "").strip().lower()
            if not answer:
                unanswered.append(item_id)
                continue
            choice = {"a": "CS1", "b": "CS2", "tie": "tie", "neither": "neither"}.get(answer)
            if choice is None:
                raise ValueError(f"{path.name}, {item_id}: answer {values[4]!r} is not A, B, Tie or Neither.")
            records.append({**item, "answer": choice,
                            "preferred": choice if choice in ("tie", "neither") else item[f"{choice} system"],
                            "comments": [values[5], values[6], values[7]]})
    workbook.close()  # read-only mode keeps the file open otherwise
    if seen != set(key):
        raise ValueError(f"{path.name}: ids differ from the key ({len(seen)} found, {len(key)} in the key).")
    return records, unanswered


def judgelm_outcomes(config: ExperimentConfig, systems: tuple[str, str]) -> dict:
    """(dataset, message id) -> JudgeLM's preferred system (or 'tie'), both orders combined as in
    the judge summary: mean of the two outcomes for systems[0] (win 1, tie 0.5, loss 0)."""
    points = defaultdict(list)
    for record in read_jsonl(config.judgments_path):
        if {record["system_a"], record["system_b"]} != set(systems):
            continue
        winner = record["judgment"]["winner"]
        if winner == "tie":
            value = 0.5
        else:
            winning = record["response_1_strategy"] if winner == "response_1" else record["response_2_strategy"]
            value = float(winning == systems[0])
        points[(record["source"], record["id"])].append(value)
    outcome = {}
    for message, values in points.items():
        mean = sum(values) / len(values)
        outcome[message] = systems[0] if mean > 0.5 else systems[1] if mean < 0.5 else "tie"
    return outcome


def results(config: ExperimentConfig, path: Path) -> dict:
    """Preferences of one annotator for the comparison named by the file (<name>_<annotator>.xlsx):
    wins per system with a sign test (scipy), choices of A vs B, and agreement with JudgeLM on the
    same messages (share and Cohen's kappa, scikit-learn)."""
    from scipy.stats import binomtest
    from sklearn.metrics import cohen_kappa_score

    name = next((n for n in COMPARISONS if path.stem.startswith(n + "_")), None)
    if name is None:
        raise ValueError(f"{path.name}: the file name must start with one of {sorted(COMPARISONS)} + '_'.")
    systems = COMPARISONS[name]
    records, unanswered = read_annotations(path, config.output_dir / "human_eval" / f"{name}_key.csv")
    judge = judgelm_outcomes(config, systems)
    summary = {"comparison": name, "systems": systems, "annotations": path.name,
               "unanswered": unanswered, "datasets": {}}
    for dataset in (*DATASETS, "all"):
        subset = [r for r in records if dataset in ("all", r["dataset"])]
        if not subset:
            summary["datasets"][dataset] = {"items": 0}
            continue
        wins = {s: sum(r["preferred"] == s for r in subset) for s in systems}
        ties = sum(r["preferred"] == "tie" for r in subset)
        decided = wins[systems[0]] + wins[systems[1]]
        human = [r["preferred"] for r in subset]
        machine = [judge.get((r["dataset"], r["message_id"])) for r in subset]
        if None in machine:
            raise ValueError(f"JudgeLM judgments missing for some {dataset} items of {name}.")
        summary["datasets"][dataset] = {
            "items": len(subset), "wins": wins, "ties": ties,
            "sign_test_p": binomtest(wins[systems[0]], decided, 0.5).pvalue if decided else None,
            "chose_A": sum(r["answer"] == "CS1" for r in subset), "chose_B": sum(r["answer"] == "CS2" for r in subset),
            "judgelm": {s: machine.count(s) for s in (*systems, "tie")},
            "agreement_with_judgelm": sum(h == m for h, m in zip(human, machine)) / len(subset),
            "cohen_kappa_with_judgelm": float(cohen_kappa_score(human, machine, labels=[*systems, "tie"])),
        }
    return summary


def write_key(path: Path, rows: list[dict], with_sheet: bool) -> None:
    fields = (["sheet"] if with_sheet else []) + ["id", "dataset", "message_id", "CS1 system", "CS2 system"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)


def write_generations_workbook(path: Path, per_dataset: int) -> None:
    """--generations: the first per_dataset messages per dataset of the experiment sample, one sheet
    per dataset and OPENROUTER_COMPARISONS pair (skipped if a generation is missing)."""
    from unito_amazon.counterspeech_experiment.data import build_subset

    generations = defaultdict(dict)
    for record in read_jsonl(path):
        generations[(record["source"], record["id"])][record["generation_strategy"]] = record
    # With the same seed, a smaller sample is the beginning of a larger one.
    sample = build_subset(dataclasses.replace(ExperimentConfig(), sample_size=per_dataset))["items"]
    rows, sheets = [], []
    for source in DATASETS:
        chosen = sorted(item["id"] for item in sample if item["source"] == source)
        for systems in OPENROUTER_COMPARISONS:
            missing = [(message_id, s) for message_id in chosen for s in systems
                       if s not in generations[(source, message_id)]]
            if missing:
                print(f"{source}, {systems}: {len(missing)} generations missing (e.g. {missing[0]}), sheet skipped.")
                continue
            message_ids = chosen
            sheet = "_".join((SHEET_DATASETS[source], *(SHEET_SYSTEMS[s] for s in systems)))
            sheets.append(sheet)
            rows += sheet_rows(f"{SEED}|{sheet}", source, systems, message_ids, generations, sheet)
    out = path.parent / "human_eval"
    out.mkdir(parents=True, exist_ok=True)
    write_workbook(out / "pairwise_evaluation.xlsx", rows, sheets, guidelines=True, answers=ANSWERS_NEITHER)
    write_key(out / "pairwise_evaluation_key.csv", rows, with_sheet=True)
    for sheet in sheets:
        print(f"{sheet}: {sum(row['sheet'] == sheet for row in rows)} rows")
    print(f"Written {out / 'pairwise_evaluation.xlsx'} (key: pairwise_evaluation_key.csv)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, help="experiment folder (default: data/counterspeech_v4)")
    parser.add_argument("--per-dataset", type=int, default=25)
    parser.add_argument("--generations", type=Path,
                        help="generations.jsonl (e.g. of an OpenRouter model): one workbook with every message, "
                             "a Guidelines sheet and one sheet per dataset and comparison")
    parser.add_argument("--results", type=Path, nargs="+",
                        help="annotated workbooks (<comparison>_<annotator>.xlsx; key and results in "
                             "<output dir>/human_eval): print and save the results instead of writing the files")
    args = parser.parse_args()
    # The human evaluation was built on counterspeech_v4 (keys and annotations are there).
    config = dataclasses.replace(ExperimentConfig(), output_dir=(
        args.output_dir.resolve() if args.output_dir else PROJECT_ROOT / "data" / "counterspeech_v4"))
    if args.generations:
        write_generations_workbook(args.generations.resolve(), args.per_dataset)
        return
    if args.results:
        import json

        for path in args.results:
            summary = results(config, path.resolve())
            out = config.output_dir / "human_eval" / f"{path.stem}_results.json"
            out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary, indent=2))
            print(f"Saved to {out}")
        return
    generations = defaultdict(dict)
    for record in read_jsonl(config.generations_path):
        generations[(record["source"], record["id"])][record["generation_strategy"]] = record
    messages = sample_messages(generations, args.per_dataset)
    out = config.output_dir / "human_eval"
    out.mkdir(parents=True, exist_ok=True)
    for name, systems in COMPARISONS.items():
        missing = {s for s in systems for key in messages if s not in generations[key]}
        if missing:
            print(f"{name}: skipped, no generations for {sorted(missing)} yet.")
            continue
        rows = build_rows(name, systems, messages, generations)
        write_workbook(out / f"{name}.xlsx", rows, [SHEETS[source] for source in DATASETS])
        write_key(out / f"{name}_key.csv", rows, with_sheet=False)
        print(f"{name}: {len(rows)} rows -> {out / (name + '.xlsx')} (key: {name}_key.csv)")


if __name__ == "__main__":
    main()
