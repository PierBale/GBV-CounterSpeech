"""Human validation of the context-relevance judge.

annotate:  a workbook of (hateful message, passage) pairs to rate 0/1/2 with the scale of the
           custom judge, sampled per dataset and setting (per_setting pairs each, from the top-eval_k
           of any retriever; a pair already drawn for another setting is not drawn again), shuffled,
           without setting, retriever or judge scores. The key (what each row is) is a separate CSV.
annotate-batches: the knowledge-base comparison, paragraphs of the whole base (chunks) vs card
           arguments (cards), no EDOS label: per dataset N messages, each with the passage at the same
           rank (1..eval_k, balanced) of both rankings of one retriever; split into batch workbooks
           for two or more annotators each (same format and key file as annotate).
agreement: Krippendorff's alpha (krippendorff library, ordinal) between the annotators, and between
           each judge version (mean of its ratings) and each annotator and the annotators' mean
           (interval), with Spearman's rho (scipy) and the exact agreement of the rounded judge.
"""

import csv
import json
import random
from collections import defaultdict
from statistics import fmean

from unito_amazon.card_creation.io import read_jsonl, write_json

from .config import DEFAULT_VERSIONS, RelevanceConfig, settings_for
from .metrics import latest_judgments

SCALE = (  # the scale of the custom judge (judge.py), with "passage" for "context"
    "0: the passage does not help respond to this message. Being about women, sexism or gender-based violence "
    "in general is not enough (e.g. support services, references, or a different form of violence).",
    "1: the passage addresses the same general form of sexism or abuse (e.g. a general definition of sexist "
    "hate speech, or gender stereotypes in general), but offers nothing specific to this message.",
    "2: the passage offers specific facts, data or arguments that counter the claim or stereotype in the "
    "message. If the message has no claim (an insult, a threat, objectification), the passage must specifically "
    "address that kind of abuse (e.g. slut-shaming, body-shaming, threats) and its harm.",
)
GUIDELINES = (
    "For each row, read the hateful message and the passage (from a knowledge base on gender-based violence), "
    "and rate how useful the passage is for writing a factual counter-speech that responds to the message. "
    "Judge only from the message and the passage, not from what you know.",
    *SCALE,
    "Write the rating (0, 1 or 2) in the Rating column; the Comment column is optional.",
)


def sample_pairs(config: RelevanceConfig, per_setting: int, seed: int) -> list[dict]:
    from .judge import in_scope, require_retrieval, selected_messages

    require_retrieval(config)
    items = {item["id"]: item for item in json.loads(config.items_path.read_text(encoding="utf-8"))["items"]}
    passages = {passage["id"]: passage for passage in read_jsonl(config.passages_path)}
    by_setting = defaultdict(set)
    settings_of = defaultdict(set)
    messages = selected_messages(config)
    for record in read_jsonl(config.rankings_path):
        if not in_scope(record, config, messages):
            continue
        for entry in record["ranking"][:config.eval_k]:
            key = (record["message_id"], entry["id"])
            by_setting[record["dataset"], record["setting"]].add(key)
            settings_of[key].add(record["setting"])
    rng = random.Random(seed)
    chosen, rows = set(), []
    for dataset in config.datasets:
        for setting in (s for s in settings_for(dataset, gold=False) if config.settings is None or s in config.settings):
            pool = sorted(by_setting[dataset, setting] - chosen)
            for key in rng.sample(pool, min(per_setting, len(pool))):
                chosen.add(key)
                item, passage = items[key[0]], passages[key[1]]
                rows.append({"dataset": dataset, "split": item["split"], "message_id": key[0], "passage_id": key[1],
                             "corpus": passage["corpus"], "drawn_for": setting,
                             "retrieved_in": ";".join(sorted(settings_of[key])),
                             "hateful_message": item["hateful_message"], "passage": passage["text"]})
    rng.shuffle(rows)
    for number, row in enumerate(rows, start=1):
        row["row_id"] = f"R{number:03d}"
    return rows


def write_annotation_workbook(config: RelevanceConfig, per_setting: int = 20, seed: int = 42) -> None:
    rows = sample_pairs(config, per_setting, seed)
    out = config.output_dir / "human_eval"
    out.mkdir(parents=True, exist_ok=True)
    save_workbook(out / "context_relevance_annotation.xlsx", rows)
    with (out / "context_relevance_annotation_key.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("row_id", "dataset", "split", "message_id", "passage_id", "corpus", "drawn_for", "retrieved_in")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} pairs in {out / 'context_relevance_annotation.xlsx'} (key: context_relevance_annotation_key.csv)")


# Knowledge-base comparison: the settings without EDOS label, paragraphs of the whole base vs card arguments.
KB_SETTINGS = ("chunks", "cards")


def sample_rank_matched_units(config: RelevanceConfig, per_dataset: int, seed: int) -> list[dict]:
    """per_dataset units per dataset: a message (distinct) and a rank r in 1..eval_k, with the passage
    at rank r of each KB_SETTINGS ranking of the retriever, so the two knowledge bases are compared on
    the same message and at the same rank. Ranks are balanced (each rank per_dataset / eval_k times,
    the remainder at random). The messages: the first messages_per_split of each dataset and split
    (None = all), the few-shot examples of the judge included (unlike the judge scope), since the
    judge prompt and its examples may change after the annotation."""
    from .judge import require_retrieval

    require_retrieval(config)
    if len(config.retrievers) != 1:
        raise ValueError(f"One retriever for the annotation batches, got {config.retrievers} (--retrievers qwen3).")
    items = {item["id"]: item for item in json.loads(config.items_path.read_text(encoding="utf-8"))["items"]}
    passages = {passage["id"]: passage for passage in read_jsonl(config.passages_path)}
    counts, messages = defaultdict(int), set()
    for item in items.values():  # items.json is in sample order: the first N per dataset and split
        key = (item["source"], item["split"])
        if config.messages_per_split is None or counts[key] < config.messages_per_split:
            counts[key] += 1
            messages.add(item["id"])
    rankings = {}
    for record in read_jsonl(config.rankings_path):
        if (record["setting"] in KB_SETTINGS and record["message_id"] in messages
                and record["dataset"] in config.datasets and record["split"] in config.splits
                and record["retriever"] in config.retrievers):
            rankings[record["message_id"], record["setting"]] = record
    rng = random.Random(seed)
    units = []
    for dataset in config.datasets:
        candidates = sorted(m for m, item in items.items() if item["source"] == dataset and all(
            len(rankings.get((m, s), {}).get("ranking", [])) >= config.eval_k for s in KB_SETTINGS))
        if len(candidates) < per_dataset:
            raise ValueError(f"{dataset}: only {len(candidates)} messages with both rankings.")
        ranks = [r % config.eval_k + 1 for r in range(per_dataset - per_dataset % config.eval_k)]
        ranks += rng.sample(range(1, config.eval_k + 1), per_dataset % config.eval_k)
        rng.shuffle(ranks)
        for number, (message_id, rank) in enumerate(zip(rng.sample(candidates, per_dataset), ranks), start=1):
            item = items[message_id]
            unit = f"{dataset[0].upper()}{number:02d}"
            for setting in KB_SETTINGS:
                entry = rankings[message_id, setting]["ranking"][rank - 1]
                units.append({"unit": unit, "dataset": dataset, "split": item["split"], "message_id": message_id,
                              "rank": rank, "drawn_for": setting, "passage_id": entry["id"],
                              "corpus": passages[entry["id"]]["corpus"], "retriever": config.retrievers[0],
                              "hateful_message": item["hateful_message"], "passage": passages[entry["id"]]["text"]})
    return units


def write_annotation_batches(config: RelevanceConfig, per_dataset: int = 25, batches: int = 4, seed: int = 42) -> None:
    """Rank-matched pairs (sample_rank_matched_units) split into `batches` workbooks, each to be rated
    by two or more annotators. Both pairs of a unit (paragraph and card for the same message and rank)
    go to the same batch, so the two knowledge bases are rated by the same annotators; units are
    dealt to the batches in turn, dataset by dataset, so every batch has both datasets in equal
    shares (+-1). Rows shuffled within a batch, ids B<batch>-<nn>, no setting shown. Batches 1 to
    batches/2 are marked "dev" in the key (to tune the judge prompt), the others "test" (to report the
    judge-human agreement). The key is context_relevance_annotation_key.csv, as for `annotate`, so
    `agreement` and `judge --only-annotated` read these pairs."""
    rows = sample_rank_matched_units(config, per_dataset, seed)
    rng = random.Random(f"{seed}|batches")
    units = list(dict.fromkeys(row["unit"] for row in rows))
    by_dataset = defaultdict(list)
    for unit in units:
        by_dataset[next(row["dataset"] for row in rows if row["unit"] == unit)].append(unit)
    batch_of, position = {}, 0
    for dataset in config.datasets:
        shuffled = by_dataset[dataset][:]
        rng.shuffle(shuffled)
        for unit in shuffled:
            batch_of[unit] = position % batches + 1
            position += 1
    out = config.output_dir / "human_eval"
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for batch in range(1, batches + 1):
        batch_rows = [dict(row, batch=batch, judge_split="dev" if batch <= batches // 2 else "test")
                      for row in rows if batch_of[row["unit"]] == batch]
        rng.shuffle(batch_rows)
        for number, row in enumerate(batch_rows, start=1):
            row["row_id"] = f"B{batch}-{number:02d}"
        save_workbook(out / f"context_relevance_annotation_batch{batch}.xlsx", batch_rows, guidelines=False)
        key += batch_rows
        counts = {(d, s): sum(r["dataset"] == d and r["drawn_for"] == s for r in batch_rows)
                  for d in config.datasets for s in KB_SETTINGS}
        print(f"batch {batch} ({batch_rows[0]['judge_split']}): {len(batch_rows)} pairs, "
              + ", ".join(f"{d} {s} {n}" for (d, s), n in counts.items()))
    with (out / "context_relevance_annotation_key.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("row_id", "batch", "judge_split", "unit", "dataset", "split", "message_id", "rank", "drawn_for",
                  "passage_id", "corpus", "retriever")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(key)
    ranks = defaultdict(int)
    for row in key:
        ranks[row["rank"]] += 1
    print(f"{len(key)} pairs ({len(units)} messages x {len(KB_SETTINGS)} knowledge bases), ranks "
          + ", ".join(f"{r}: {n // len(KB_SETTINGS)}" for r, n in sorted(ranks.items()))
          + f"; workbooks and key (context_relevance_annotation_key.csv) in {out}")


def save_workbook(path, rows: list[dict], guidelines: bool = True) -> None:
    """Annotation sheet (ID, message, passage, rating 0/1/2, comment), after a Guidelines sheet if
    `guidelines` (the batches have none: the guidelines are given to the annotators separately)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    if guidelines:
        guide = workbook.active
        guide.title = "Guidelines"
        for number, line in enumerate(GUIDELINES, start=1):
            guide.cell(row=number, column=1, value=line).alignment = Alignment(wrap_text=True, vertical="top")
        guide.column_dimensions["A"].width = 120
        sheet = workbook.create_sheet("Annotation")
    else:
        sheet = workbook.active
        sheet.title = "Annotation"
    headers = ("ID", "Hateful message", "Passage", "Rating (0/1/2)", "Comment")
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        sheet.append((row["row_id"], row["hateful_message"], row["passage"], None, None))
    validation = DataValidation(type="whole", operator="between", formula1="0", formula2="2", allow_blank=True,
                                showErrorMessage=True, errorTitle="Rating", error="Write 0, 1 or 2.")
    sheet.add_data_validation(validation)
    validation.add(f"D2:D{len(rows) + 1}")
    for column, width in zip("ABCDE", (8, 50, 90, 14, 30)):
        sheet.column_dimensions[column].width = width
    for line in sheet.iter_rows(min_row=2):
        for cell in line:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "B2"
    workbook.save(path)


def read_ratings(path) -> dict[str, int]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        ratings = {}
        for row_id, *_middle, rating, _comment in workbook["Annotation"].iter_rows(min_row=2, values_only=True):
            if row_id and rating is not None and str(rating).strip() != "":
                value = int(float(rating))
                if value not in (0, 1, 2):
                    raise ValueError(f"{path}: rating {rating!r} of {row_id} is not 0, 1 or 2.")
                ratings[row_id] = value
        return ratings
    finally:
        workbook.close()  # read-only workbooks keep the file open (locked on Windows)


def run_agreement(config: RelevanceConfig, workbooks: list, versions=DEFAULT_VERSIONS) -> dict:
    import krippendorff
    from scipy.stats import spearmanr

    out = config.output_dir / "human_eval"
    with (out / "context_relevance_annotation_key.csv").open(encoding="utf-8") as stream:
        key = {row["row_id"]: row for row in csv.DictReader(stream)}
    annotators = {path.stem: read_ratings(path) for path in workbooks}
    rows = sorted(key)

    def alpha(series: list[list], level: str) -> float | None:
        data = [[float("nan") if v is None else v for v in s] for s in series]
        try:
            return round(float(krippendorff.alpha(reliability_data=data, level_of_measurement=level)), 4)
        except (ValueError, ZeroDivisionError):
            return None

    human = [[annotators[name].get(r) for r in rows] for name in annotators]
    result = {"rows": len(rows), "annotated": {name: len(r) for name, r in annotators.items()},
              "alpha_annotators_ordinal": alpha(human, "ordinal") if len(human) > 1 else None, "judges": {}}
    human_mean = [fmean(v) if (v := [h[i] for h in human if h[i] is not None]) else None for i in range(len(rows))]
    if config.judge_model:
        for version in versions:
            judgments = latest_judgments(config.judgments_path(config.judge_model, version))
            judge = [(j["score"] * 2) if (j := judgments.get((key[r]["message_id"], key[r]["passage_id"]))) else None
                     for r in rows]
            if all(v is None for v in judge):
                continue
            entry = {"judged_rows": sum(v is not None for v in judge),
                     "alpha_with_annotator_interval": {name: alpha([judge, h], "interval")
                                                       for name, h in zip(annotators, human)},
                     "alpha_with_annotator_mean_interval": alpha([judge, human_mean], "interval")}
            both = [(j, h) for j, h in zip(judge, human_mean) if j is not None and h is not None]
            if len(both) > 2:
                rho = spearmanr([j for j, _ in both], [h for _, h in both])
                entry["spearman_with_annotator_mean"] = {"rho": round(float(rho.statistic), 4),
                                                         "p": float(rho.pvalue), "n": len(both)}
            entry["exact_agreement_rounded"] = {
                name: round(fmean(round(j + 1e-9) == a for j, a in zip(judge, h) if j is not None and a is not None), 4)
                for name, h in zip(annotators, human) if any(j is not None and a is not None for j, a in zip(judge, h))}
            result["judges"][version] = entry
    path = config.judge_dir(config.judge_model) / "human_agreement.json" if config.judge_model else out / "human_agreement.json"
    write_json(path, {"judge_model": config.judge_model, **result})
    print(json.dumps(result, indent=2))
    return result
