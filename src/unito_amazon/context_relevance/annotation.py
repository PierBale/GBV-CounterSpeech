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
agreement-batches: the same for the annotate-batches workbooks (human_eval/annotations/batch<N>_<annotator>.xlsx),
           plus the human scores of paragraphs vs cards (run_batch_agreement).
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
        # Columns ID, message, passage, rating, comment; workbooks saved by other editors (e.g. Google
        # Sheets) have empty trailing rows and may drop the empty comment cell.
        for values in workbook["Annotation"].iter_rows(min_row=2, max_col=5, values_only=True):
            row_id, rating = (values[0], values[3]) if len(values) >= 4 else (None, None)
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


def read_batch_annotations(folder, key: dict) -> dict[str, dict[str, int]]:
    """annotator -> row_id -> rating, from the batch workbooks returned by the annotators, as
    <folder>/batch<N>/<annotator>.xlsx or <folder>/batch<N>_<annotator>.xlsx. An annotator may have
    several batches (same name: same annotator); the batch of each file is checked against its row ids."""
    import re

    annotators = defaultdict(dict)
    files = sorted(folder.glob("*.xlsx")) + sorted(folder.glob("batch*/*.xlsx"))
    files = [path for path in files if not path.name.startswith("~$")]  # Excel lock files
    if not files:
        raise SystemExit(f"No .xlsx in {folder}: put the annotated batches there as batch<N>/<annotator>.xlsx.")
    for path in files:
        if path.parent != folder:
            match = re.fullmatch(r"batch(\d+)", path.parent.name)
            batch, annotator = (match.group(1) if match else None), path.stem
        else:
            match = re.fullmatch(r"batch(\d+)_(.+)", path.stem)
            batch, annotator = (match.group(1), match.group(2)) if match else (None, None)
        if batch is None:
            raise SystemExit(f"{path}: use batch<N>/<annotator>.xlsx or batch<N>_<annotator>.xlsx.")
        annotator = annotator.strip(" _-").lower()
        ratings = read_ratings(path)
        unknown = [r for r in ratings if r not in key]
        wrong = [r for r in ratings if r in key and key[r]["batch"] != batch]
        if unknown:
            raise SystemExit(f"{path}: rows not in the key {unknown[:5]}.")
        if wrong:  # e.g. the workbook of another batch saved under this one: not counted twice
            print(f"WARNING {path.relative_to(folder)}: rows of batch {key[wrong[0]]['batch']}, not {batch}: skipped")
            continue
        expected = sum(row["batch"] == batch for row in key.values())
        print(f"{path.relative_to(folder)}: batch {batch}, {annotator}, {len(ratings)}/{expected} rated")
        annotators[annotator].update(ratings)
    return dict(annotators)


def pseudonyms(names: list[str]) -> dict[str, str]:
    """Annotator codes for the output files (A01, A02, ...: no names in the results); the mapping is
    only printed."""
    codes = {name: f"A{number:02d}" for number, name in enumerate(sorted(names), start=1)}
    print("Annotator codes (not saved): " + ", ".join(f"{code} = {name}" for name, code in codes.items()))
    return codes


def rank_correlations(x: list, y: list) -> tuple:
    """Spearman's rho and Kendall's tau-b (scipy); None when undefined (fewer than 3 values or a
    constant series)."""
    from scipy.stats import kendalltau, spearmanr

    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None, None
    return float(spearmanr(x, y).statistic), float(kendalltau(x, y, variant="b").statistic)


def annotator_reliability(annotators: dict, key: dict) -> list[dict]:
    """Each annotator in each batch against the others of the batch (leave one out): Krippendorff's
    alpha (interval), Spearman's rho and Kendall's tau-b between their ratings and the mean of the other
    annotators on the same rows, and the exact agreement with each other annotator, averaged."""
    import krippendorff

    out = []
    for annotator, ratings in sorted(annotators.items()):
        for batch in sorted({key[r]["batch"] for r in ratings}):
            rows = [r for r in sorted(ratings) if key[r]["batch"] == batch]
            others = {r: [annotators[o][r] for o in annotators if o != annotator and r in annotators[o]] for r in rows}
            rows = [r for r in rows if others[r]]
            try:
                alpha = round(float(krippendorff.alpha(
                    reliability_data=[[ratings[r] for r in rows], [fmean(others[r]) for r in rows]],
                    level_of_measurement="interval")), 3)
            except (ValueError, ZeroDivisionError):
                alpha = None
            same = [ratings[r] == v for r in rows for v in others[r]]
            rho, tau = rank_correlations([ratings[r] for r in rows], [fmean(others[r]) for r in rows])
            out.append({"annotator": annotator, "batch": batch, "rows": len(rows), "alpha_vs_others_mean": alpha,
                        "spearman_vs_others_mean": None if rho is None else round(rho, 3),
                        "kendall_vs_others_mean": None if tau is None else round(tau, 3),
                        "exact_agreement_vs_others": round(fmean(same), 3) if same else None,
                        "mean_rating": round(fmean(ratings[r] for r in rows), 3) if rows else None})
    return out


def run_batch_agreement(config: RelevanceConfig, folder=None, versions=DEFAULT_VERSIONS,
                        top_per_batch: int | None = None) -> dict:
    """The knowledge-base comparison (annotate-batches) once annotated:
    - agreement between the annotators: Krippendorff's alpha (krippendorff, ordinal; missing ratings
      allowed, so annotators who rated different batches share one matrix), overall and per batch,
      dataset and knowledge base, plus the mean pairwise exact agreement;
    - human scores: mean of the annotators per pair (0-2), then mean +- SD and rating distribution per
      dataset and knowledge base; paragraph vs card on the same unit (message and rank): Wilcoxon
      signed-rank (scipy) on the per-unit difference;
    - each judge version (judgments of config.judge_model on the same pairs, score x 2) against the human
      mean: alpha (interval), Spearman's rho, exact agreement of the rounded judge, mean score per
      knowledge base; on all pairs and on the dev / test batches (judge_split);
    - each annotator against the others of the batch (annotator_reliability).
    top_per_batch K: a sensitivity analysis on the K annotators of each batch most in agreement with the
    others (alpha vs the others' mean, computed on all the annotators); the alpha between the selected
    annotators is then optimistic by construction, the scores are what to look at.
    Reads human_eval/annotations/ (or folder); writes human_eval/agreement_batches[_top<K>].json and .md."""
    import krippendorff
    import numpy as np
    from scipy.stats import spearmanr, wilcoxon

    out = config.output_dir / "human_eval"
    folder = folder or out / "annotations"
    with (out / "context_relevance_annotation_key.csv").open(encoding="utf-8") as stream:
        key = {row["row_id"]: row for row in csv.DictReader(stream)}
    if "unit" not in next(iter(key.values())):
        raise SystemExit("The key is not the one of annotate-batches.")
    annotators = read_batch_annotations(folder, key)
    codes = pseudonyms(list(annotators))
    annotators = {codes[name]: ratings for name, ratings in annotators.items()}
    reliability = annotator_reliability(annotators, key)
    if top_per_batch:
        keep = set()
        for batch in sorted({entry["batch"] for entry in reliability}):
            ranked = sorted((e for e in reliability if e["batch"] == batch),
                            key=lambda e: -1e9 if e["alpha_vs_others_mean"] is None else e["alpha_vs_others_mean"],
                            reverse=True)
            keep |= {(e["annotator"], batch) for e in ranked[:top_per_batch]}
        for entry in reliability:
            entry["selected"] = (entry["annotator"], entry["batch"]) in keep
        annotators = {a: {r: v for r, v in ratings.items() if (a, key[r]["batch"]) in keep}
                      for a, ratings in annotators.items()}
        annotators = {a: ratings for a, ratings in annotators.items() if ratings}
    names = sorted(annotators)

    def subset(test) -> list[str]:
        return [r for r in sorted(key) if test(key[r])]

    def agreement(rows: list[str]) -> dict:
        matrix = [[annotators[a].get(r, np.nan) for r in rows] for a in names]
        matrix = [line for line in matrix if not all(np.isnan(v) for v in line)]
        rated = sum(sum(not np.isnan(line[i]) for line in matrix) >= 2 for i in range(len(rows)))
        try:
            alpha = round(float(krippendorff.alpha(reliability_data=matrix, level_of_measurement="ordinal")), 3)
        except (ValueError, ZeroDivisionError):
            alpha = None
        pairs = [[annotators[a][r] == annotators[b][r] for r in rows if r in annotators[a] and r in annotators[b]]
                 for i, a in enumerate(names) for b in names[i + 1:]]
        same = [v for pair in pairs for v in pair]
        # Rank correlation of every two annotators on the rows both rated, averaged over the pairs
        # where it is defined (as the mean pairwise Cohen's kappa of the pairwise evaluation).
        rhos, taus = [], []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = [r for r in rows if r in annotators[a] and r in annotators[b]]
                rho, tau = rank_correlations([annotators[a][r] for r in shared], [annotators[b][r] for r in shared])
                if rho is not None:
                    rhos.append(rho)
                    taus.append(tau)
        return {"pairs_rated_twice": rated, "annotators": len(matrix), "alpha_ordinal": alpha,
                "exact_agreement": round(fmean(same), 3) if same else None,
                "mean_pairwise_spearman": round(fmean(rhos), 3) if rhos else None,
                "mean_pairwise_kendall": round(fmean(taus), 3) if taus else None,
                "annotator_pairs_correlated": len(rhos)}

    human = {r: fmean(v) for r in key if (v := [annotators[a][r] for a in names if r in annotators[a]])}
    all_ratings = {r: [annotators[a][r] for a in names if r in annotators[a]] for r in key}
    groups = {"all": subset(lambda k: True),
              **{f"batch {b}": subset(lambda k, b=b: k["batch"] == b) for b in sorted({k["batch"] for k in key.values()})},
              **{d: subset(lambda k, d=d: k["dataset"] == d) for d in config.datasets},
              **{s: subset(lambda k, s=s: k["drawn_for"] == s) for s in KB_SETTINGS}}
    result = {"annotations": str(folder), "top_per_batch": top_per_batch, "annotator_reliability": reliability,
              "annotators": {a: len(annotators[a]) for a in names},
              "pairs": len(key), "pairs_rated": len(human),
              "agreement": {name: agreement(rows) for name, rows in groups.items()}, "scores": {}, "judges": {}}

    for dataset in (*config.datasets, "all"):
        entry = {}
        for setting in KB_SETTINGS:
            rows = subset(lambda k: k["drawn_for"] == setting and dataset in ("all", k["dataset"]))
            values = [human[r] for r in rows if r in human]
            ratings = [v for r in rows for v in all_ratings[r]]
            entry[setting] = {"pairs": len(values), "mean": round(float(np.mean(values)), 3) if values else None,
                              "sd": round(float(np.std(values, ddof=1)), 3) if len(values) > 1 else None,
                              "ratings": {str(v): ratings.count(v) for v in (0, 1, 2)}}
        by_unit = defaultdict(dict)
        for r in subset(lambda k: dataset in ("all", k["dataset"])):
            if r in human:
                by_unit[key[r]["unit"]][key[r]["drawn_for"]] = human[r]
        diff = [u["cards"] - u["chunks"] for u in by_unit.values() if len(u) == 2]
        entry["cards_minus_chunks"] = {
            "units": len(diff), "mean": round(float(np.mean(diff)), 3) if diff else None,
            "cards_better": sum(d > 0 for d in diff), "chunks_better": sum(d < 0 for d in diff),
            "wilcoxon_p": float(wilcoxon(diff).pvalue) if any(diff) else None}
        result["scores"][dataset] = entry

    if config.judge_model:
        for version in versions:
            judgments = latest_judgments(config.judgments_path(config.judge_model, version))
            judge = {r: j["score"] * 2 for r in key
                     if (j := judgments.get((key[r]["message_id"], key[r]["passage_id"]))) is not None}
            if not judge:
                continue
            entry = {}
            for split in ("all", "dev", "test"):
                rows = [r for r in subset(lambda k: split in ("all", k["judge_split"])) if r in judge and r in human]
                if len(rows) < 3:
                    continue
                rho = spearmanr([judge[r] for r in rows], [human[r] for r in rows])
                entry[split] = {
                    "pairs": len(rows),
                    "alpha_interval_with_human_mean": round(float(krippendorff.alpha(
                        reliability_data=[[judge[r] for r in rows], [human[r] for r in rows]],
                        level_of_measurement="interval")), 3),
                    "spearman": round(float(rho.statistic), 3), "spearman_p": float(rho.pvalue),
                    "kendall": round(rank_correlations([judge[r] for r in rows], [human[r] for r in rows])[1], 3),
                    "exact_agreement_rounded": round(fmean(round(judge[r] + 1e-9) == a for r in rows
                                                           for a in all_ratings[r]), 3),
                    "judge_mean": {s: round(fmean(judge[r] for r in rows if key[r]["drawn_for"] == s), 3)
                                   for s in KB_SETTINGS if any(key[r]["drawn_for"] == s for r in rows)}}
            result["judges"][version] = entry

    name = f"agreement_batches_top{top_per_batch}" if top_per_batch else "agreement_batches"
    write_json(out / f"{name}.json", {"judge_model": config.judge_model, **result})
    (out / f"{name}.md").write_text(batch_markdown(result, config), encoding="utf-8")
    (out / f"{name}.tex").write_text(batch_latex(result, config), encoding="utf-8")
    batch_boxplot(result, config, key, human, out / f"{name}_boxplot")
    print(f"Written {out / name}.md, .tex, .json and _boxplot.pdf / .png")  # .md not printed: Windows consoles
    return result


def batch_boxplot(result: dict, config: RelevanceConfig, key: dict, human: dict, out_stem) -> None:
    """Box plots of the human context relevance per pair (mean of its annotators, 0-2): paragraph vs argument
    card, per dataset and overall; every pair is a point (horizontal jitter only), the white diamond is the mean,
    and above each group the mean card - paragraph difference on the same units with its Wilcoxon p (from result).
    Colors of the project palette (#6f866b, #97a572, #cfc177, #ffd985), too light for lines on white: used as box
    fills only, with dark outlines and dark points; the knowledge bases are also named in the legend.
    Monospace font; written as out_stem.pdf (fonts embedded) and .png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    ink, muted, grid, edge = "#191919", "#666666", "#e6e6e6", "#3d3d3d"
    kb = {"chunks": ("Paragraph", "#6d9167"), "cards": ("Card", "#d7c042")}  # palette slots 1 and 3, chroma x 1.5 (OKLCH)
    heads = {"edos": "EDOS", "multiconan": "MTCo", "all": "All"}
    datasets = [d for d in (*config.datasets, "all") if d in result["scores"]]
    plt.rcParams.update({"font.family": "monospace", "font.size": 7, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": muted, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rng = np.random.default_rng(0)
    labels = []
    for group, dataset in enumerate(datasets):
        for offset, (setting, (name, color)) in zip((-0.2, 0.2), kb.items()):
            values = [v for r, v in human.items() if key[r]["drawn_for"] == setting
                      and dataset in ("all", key[r]["dataset"])]
            x = group + offset
            ax.boxplot([values], positions=[x], widths=0.3, patch_artist=True, showfliers=False, whis=(0, 100),
                       boxprops={"facecolor": color, "edgecolor": edge, "linewidth": 0.8},
                       whiskerprops={"color": edge, "linewidth": 0.8}, capprops={"color": edge, "linewidth": 0.8},
                       medianprops={"color": ink, "linewidth": 1.4})
            ax.scatter(x + rng.uniform(-0.09, 0.09, len(values)), values, s=6, color=ink, alpha=0.45,
                       linewidths=0, zorder=3)
            ax.scatter([x], [np.mean(values)], marker="D", s=16, facecolor="white", edgecolor=ink, linewidths=0.8,
                       zorder=4)
            count = len(values)
        labels.append(f"{heads[dataset]}\nn={count}")
        diff = result["scores"][dataset]["cards_minus_chunks"]
        p = diff["wilcoxon_p"]
        p_text = "p<0.001" if p is not None and p < 0.001 else ("p=–" if p is None else f"p={p:.3f}")
        ax.text(group, 2.1, f"Δ {diff['mean']:+.2f}\n{p_text}", ha="center", va="bottom", fontsize=6, color=ink,
                linespacing=1.3)
    ax.set_xticks(range(len(datasets)), labels)
    ax.set_xlim(-0.55, len(datasets) - 0.45)
    ax.set_ylim(-0.1, 2.5)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_ylabel("Context relevance\n(mean of the annotators)")
    ax.yaxis.grid(True, color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(muted)
    ax.tick_params(axis="both", length=0)
    ax.legend(handles=[Patch(facecolor=color, edgecolor=edge, linewidth=0.8, label=name) for name, color in kb.values()],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.2,
              columnspacing=1.5)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def batch_latex(result: dict, config: RelevanceConfig) -> str:
    """The paper tables of agreement-batches: human context relevance of paragraphs vs argument cards
    (mean of the annotators per pair, card - paragraph on the same unit) and the inter-annotator agreement."""
    columns = [d for d in (*config.datasets, "all") if d in result["scores"]]
    heads = {"edos": "EDOS", "multiconan": "MTCo", "all": "All"}
    kb = {"chunks": "Paragraph", "cards": "Argument card"}
    top = result.get("top_per_batch")

    def p_text(p):
        return "--" if p is None else ("$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$")

    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "c" * len(columns) + "}",
             r"\toprule", r"\textbf{Knowledge base} & " + " & ".join(rf"\textbf{{{heads[d]}}}" for d in columns) + r" \\",
             r"\midrule"]
    for setting in KB_SETTINGS:
        cells = []
        for d in columns:
            s, other = result["scores"][d][setting], result["scores"][d][KB_SETTINGS[1 - KB_SETTINGS.index(setting)]]
            text = "--" if s["mean"] is None else f"{s['mean']:.2f} $\\pm$ {s['sd']:.2f}"
            if s["mean"] is not None and other["mean"] is not None and round(s["mean"], 2) > round(other["mean"], 2):
                text = rf"\textbf{{{text}}}"
            cells.append(text)
        lines.append(f"{kb[setting]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    diffs = [result["scores"][d]["cards_minus_chunks"] for d in columns]
    lines.append(r"$\Delta$ card $-$ paragraph & " + " & ".join(
        "--" if x["mean"] is None else f"{x['mean']:+.2f}" for x in diffs) + r" \\")
    lines.append(r"Wilcoxon & " + " & ".join(p_text(x["wilcoxon_p"]) for x in diffs) + r" \\")
    lines.append(r"Card / paragraph better & " + " & ".join(
        f"{x['cards_better']} / {x['chunks_better']}" for x in diffs) + r" \\")
    lines += [r"\midrule", r"\multicolumn{" + str(len(columns) + 1) + r"}{l}{\textit{Ratings 0 / 1 / 2 (\%)}} \\"]
    for setting in KB_SETTINGS:
        cells = []
        for d in columns:
            counts = result["scores"][d][setting]["ratings"]
            total = sum(counts.values())
            cells.append(" / ".join(f"{100 * counts[v] / total:.0f}" for v in ("0", "1", "2")) if total else "--")
        lines.append(f"{kb[setting]} & " + " & ".join(cells) + r" \\")
    units = {d: result["scores"][d]["cards_minus_chunks"]["units"] for d in columns}
    ratings = sum(sum(result["scores"]["all"][s]["ratings"].values()) for s in KB_SETTINGS) if "all" in columns else None
    lines += [r"\bottomrule", r"\end{tabular}",
              (r"\caption{Human context relevance of the retrieved evidence for the hateful message "
               r"(0 = not relevant, 1 = partially relevant, 2 = relevant): mean $\pm$ SD over the "
               r"passage--message pairs of the mean rating of the annotators. Paragraph and argument card are "
               r"compared on the same units (same message, same rank, Qwen3-Embedding-8B retriever): "
               + ", ".join(f"{units[d]} {heads[d]}" for d in columns if d != "all") + r" units"
               + (rf", {result['pairs_rated']} pairs, {ratings} ratings by {len(result['annotators'])} annotators"
                  if ratings else "")
               + (rf" (only the {top} annotators per batch most in agreement with the others)" if top else "")
               + r". $\Delta$: mean per-unit difference, Wilcoxon signed-rank test on the paired units. "
               r"Higher mean of each dataset in bold.}"),
              r"\label{tab:human-context-relevance" + (f"-top{top}" if top else "") + "}", r"\end{table}", ""]

    names = {"all": "All", "edos": "EDOS", "multiconan": "MTCo", "chunks": "Paragraph", "cards": "Argument card"}
    rows = [g for g in ("all", *config.datasets, *KB_SETTINGS) if g in result["agreement"]]
    lines += [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lccccc}", r"\toprule",
              r"\textbf{Subset} & \textbf{Pairs} & \textbf{Annot.} & \textbf{$\alpha$} & \textbf{Exact} & "
              r"\textbf{$\rho$} \\", r"\midrule"]
    for g in rows:
        a = result["agreement"][g]
        cells = ["--" if a[k] is None else f"{a[k]:.3f}" for k in ("alpha_ordinal", "exact_agreement", "mean_pairwise_spearman")]
        lines.append(f"{names[g]} & {a['pairs_rated_twice']} & {a['annotators']} & " + " & ".join(cells) + r" \\")
        if g == "all":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              (r"\caption{Inter-annotator agreement on the human context relevance"
               + (rf" (only the {top} annotators per batch most in agreement with the others: optimistic by construction)"
                  if top else "")
               + r". Pairs: pairs rated by at least two annotators. $\alpha$: Krippendorff's alpha (ordinal, "
               r"missing ratings allowed); Exact: exact agreement, mean over the annotator pairs that rated the same "
               r"passage; $\rho$: Spearman correlation, mean over the annotator pairs.}"),
              r"\label{tab:human-context-relevance-agreement" + (f"-top{top}" if top else "") + "}", r"\end{table}", ""]
    return "\n".join(lines)


def batch_markdown(result: dict, config: RelevanceConfig) -> str:
    names = {"chunks": "Paragraph", "cards": "Argument (card)", "edos": "EDOS", "multiconan": "MTCo", "all": "Totale"}
    top = result.get("top_per_batch")
    lines = ["# Context relevance: valutazione umana (paragraph vs card)"
             + (f", solo i {top} annotatori più concordi per batch" if top else ""), "",
             f"- annotazioni: {result['annotations']}",
             "- annotatori: " + ", ".join(f"{a} ({n} coppie)" for a, n in result["annotators"].items()),
             f"- coppie valutate: {result['pairs_rated']}/{result['pairs']}", "",
             "## Agreement tra annotatori", "",
             "| Sottoinsieme | Coppie valutate da ≥2 | Annotatori | α ordinale | Accordo esatto | "
             "ρ medio a coppie | τ-b medio a coppie | Coppie di annotatori |", "|---|---|---|---|---|---|---|---|"]
    for name, a in result["agreement"].items():
        cells = [a[k] if a[k] is not None else "–" for k in ("alpha_ordinal", "exact_agreement",
                                                             "mean_pairwise_spearman", "mean_pairwise_kendall")]
        lines.append(f"| {names.get(name, name)} | {a['pairs_rated_twice']} | {a['annotators']} | "
                     + " | ".join(map(str, cells)) + f" | {a['annotator_pairs_correlated']} |")
    lines += ["", "## Accordo di ogni annotatore con gli altri del batch (leave-one-out, tutti gli annotatori)", "",
              "| Batch | Annotatore | Righe | α intervallo vs media degli altri | ρ vs media | τ-b vs media | "
              "Accordo esatto vs altri | Rating medio |" + (" Selezionato |" if top else ""),
              "|---|---|---|---|---|---|---|---|" + ("---|" if top else "")]
    for e in sorted(result["annotator_reliability"],
                    key=lambda e: (e["batch"], -(e["alpha_vs_others_mean"] if e["alpha_vs_others_mean"] is not None else -9))):
        lines.append(f"| {e['batch']} | {e['annotator']} | {e['rows']} | {e['alpha_vs_others_mean']} | "
                     f"{e['spearman_vs_others_mean']} | {e['kendall_vs_others_mean']} | "
                     f"{e['exact_agreement_vs_others']} | {e['mean_rating']} |"
                     + ((" sì |" if e.get("selected") else " |") if top else ""))
    if top:
        lines += ["", f"Selezione: per ogni batch i {top} annotatori con α più alto contro la media degli altri. "
                      "L'α tra i selezionati è ottimista per costruzione: contano soprattutto gli score."]
    lines += ["", "## Score medi umani (0–2, media degli annotatori per coppia)", "",
              "| Dataset | Knowledge base | Coppie | Media ± SD | Rating 0 / 1 / 2 |", "|---|---|---|---|---|"]
    for dataset, entry in result["scores"].items():
        for setting in KB_SETTINGS:
            s = entry[setting]
            mean = f"{s['mean']:.2f} ± {s['sd']:.2f}" if s["sd"] is not None else "–"
            lines.append(f"| {names[dataset]} | {names[setting]} | {s['pairs']} | {mean} | "
                         + " / ".join(str(s["ratings"][v]) for v in ("0", "1", "2")) + " |")
        d = entry["cards_minus_chunks"]
        p = ("<0.001" if d["wilcoxon_p"] < 0.001 else f"{d['wilcoxon_p']:.3f}") if d["wilcoxon_p"] is not None else "–"
        lines.append(f"| {names[dataset]} | *card − paragraph* | {d['units']} unità | "
                     f"{d['mean'] if d['mean'] is not None else '–'} | card meglio {d['cards_better']}, "
                     f"paragraph meglio {d['chunks_better']}, Wilcoxon p = {p} |")
    if result["judges"]:
        lines += ["", f"## Giudice ({config.judge_model}) contro la media umana", "",
                  "| Versione | Batch | Coppie | α intervallo | Spearman ρ (p) | Kendall τ-b | Accordo esatto (arrotondato) | "
                  "Media giudice paragraph / card |", "|---|---|---|---|---|---|---|---|"]
        for version, entry in result["judges"].items():
            for split, e in entry.items():
                means = " / ".join(f"{e['judge_mean'].get(s, float('nan')):.2f}" for s in KB_SETTINGS)
                lines.append(f"| {version} | {split} | {e['pairs']} | {e['alpha_interval_with_human_mean']} | "
                             f"{e['spearman']} ({e['spearman_p']:.3g}) | {e['kendall']} | {e['exact_agreement_rounded']} | {means} |")
    lines += ["", "Note: α di Krippendorff (libreria krippendorff) con rating mancanti ammessi; accordo esatto = "
              "media sulle coppie di annotatori che hanno valutato la stessa riga; Wilcoxon appaiato sulle unità "
              "(stesso messaggio e stesso rank); giudice = score × 2, batch dev/test come nella chiave.", ""]
    return "\n".join(lines)
