"""LaTeX tables of the counter-speech experiment (run from src after the judge stage).

  python counterspeech_experiment_tables.py [--output-dir ../data/counterspeech_v5]

Writes to <output dir>/tables/ (default data/counterspeech_v5/tables/):
  judgelm_pairwise.tex        wins/losses/ties per pair and dataset (both orders combined)
  examples_edos.tex           qualitative examples, EDOS (predicted and gold label)
  examples_multiconan.tex     qualitative examples, MultiCONAN (predicted label)
  examples_edos_label_mismatch.tex  EDOS examples where predicted and gold labels differ
  metrics.tex                 automatic metrics, EDOS and MultiCONAN (after the metrics stage)
  judgelm_order_agreement.tex agreement of JudgeLM with itself across presentation orders
  quality.tex                 reference-free quality metrics (after the quality stage)

  python counterspeech_experiment_tables.py --quality PATH/quality_summary.json
writes quality.tex next to that file (e.g. the quality metrics of an OpenRouter model).
"""

import json
from collections import defaultdict

from unito_amazon.card_creation.io import read_jsonl
from unito_amazon.counterspeech_experiment.config import STRATEGIES, ExperimentConfig

BASE_NAMES = {
    "zero_shot": "Zero-shot",
    "rag": "RAG",
    "rag_label": "Card (par.)-RAG + EDOS",
    "rag_label_query": "RAG + EDOS",
    "card_rag": "Card-RAG",
    "card_rag_label": "Card-RAG + EDOS",
    "hybrid_rag": "Hybrid RAG (cards + chunks)",
    "hybrid_rag_label": "Hybrid RAG + EDOS",
    # OpenRouter only: the evidence of rag_label_query / card_rag_label, the category also in the prompt.
    "rag_label_query_gen": "RAG + EDOS + G",
    "card_rag_label_gen": "Card-RAG + EDOS + G",
}
GOLD_OF = {"rag_gold_label": "rag_label", "card_rag_gold_label": "card_rag_label",
           "hybrid_rag_gold_label": "hybrid_rag_label"}  # gold-label system -> its predicted-label one


PARAGRAPH_SYSTEMS = {"rag_label", "rag_gold_label"}  # evidence: the paragraphs the cards were made from


def system_names(systems) -> dict:
    """Display names. Qualifiers are added only when needed to tell systems apart: "(pred.)" and
    "(gold)" when a gold-label system is among the systems (the EDOS label is otherwise the
    predicted one), "Card (arg.)-RAG" when a Card (par.)-RAG system is (otherwise "Card-RAG")."""
    systems = set(systems)
    gold = bool(systems & set(GOLD_OF))
    base = dict(BASE_NAMES)
    if systems & PARAGRAPH_SYSTEMS:
        base.update({s: base[s].replace("Card-RAG", "Card (arg.)-RAG") for s in ("card_rag", "card_rag_label")})
    names = {s: name + (" (pred.)" if gold and "label" in s else "") for s, name in base.items()}
    names.update({g: base[p] + " (gold)" for g, p in GOLD_OF.items()})
    return names


CARD_SYSTEMS = ("card_rag", "card_rag_label", "card_rag_gold_label")
DATASETS = (("edos", "EDOS"), ("multiconan", "Multi-Target CONAN"))
# Systems left out of the tables and figures, per experiment folder (they are still generated and
# judged; the judge summary, Holm correction and order agreement are recomputed without them).
HIDDEN = {"counterspeech_v4": ("rag_label",)}
HYBRID_NOTE = (r" Hybrid RAG: the top cards and the top chunks (half each), retrieved independently (within "
               r"the label's pools for the label variants) and alternated in the prompt.")
QUERY_NOTE = (r" RAG + EDOS: no filter; the category and its definition are added to the hateful message in "
              r"the retrieval query over all the paragraphs, and the category is stated in the prompt.")


def label_note(keys) -> str:
    """Which EDOS label is used and what the card systems retrieve, plus the notes on the hybrid
    and label-in-query systems, for the systems in the keys (system names or 'a|b' pairs)."""
    systems = {s for key in keys for s in key.split("|")}
    paragraphs = bool(systems & PARAGRAPH_SYSTEMS)
    card = "Card (arg.)-RAG" if paragraphs else "Card-RAG"
    note = (r"pred.: EDOS label predicted by the EDOS classifier; gold: EDOS annotation (available only "
            r"for EDOS). " if systems & set(GOLD_OF) else r"EDOS label: predicted by the EDOS classifier. ")
    note += rf"{card}: the evidence is the argument of the retrieved cards"
    note += r"; Card (par.)-RAG: the paragraphs the cards were made from. " if paragraphs else ". "
    note += rf"{card} + EDOS: retrieval is restricted to the 15 cards of the EDOS label"
    note += r" (Card (par.)-RAG + EDOS: to the 15 paragraphs they were made from)" if paragraphs else ""
    note += r", and the label is stated in the prompt."
    return (note + (QUERY_NOTE if "rag_label_query" in systems else "")
            + (HYBRID_NOTE if any(s.startswith("hybrid_") for s in systems) else ""))


def load_summary(config) -> dict:
    """judge_summary.json, or, when the folder has HIDDEN systems, the summary recomputed from the
    judgments without them (so the Holm correction and the 'all pairs' agreement cover only the
    pairs shown)."""
    summary = json.loads((config.output_dir / "judge_summary.json").read_text(encoding="utf-8"))
    hidden = HIDDEN.get(config.output_dir.name, ())
    if not hidden:
        return summary
    import dataclasses

    from unito_amazon.counterspeech_experiment.judging import summarize

    shown = tuple(s for s in STRATEGIES if s not in hidden and any(s in pair for pair in summary_pairs(summary)))
    return summarize(dataclasses.replace(config, strategies=shown, judge_all_pairs=summary["judge_all_pairs"]))


def load_metrics(config) -> dict | None:
    """metrics_summary.json without the HIDDEN systems (None if the metrics stage has not run)."""
    path = config.output_dir / "metrics_summary.json"
    if not path.exists():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    hidden = HIDDEN.get(config.output_dir.name, ())
    for data in metrics["datasets"].values():
        data["strategies"] = {s: v for s, v in data["strategies"].items() if s not in hidden}
    return metrics

# Hand-picked messages where a card-based system beats both Zero-shot and RAG in
# both presentation orders, per experiment folder (the generations differ between runs).
# edos_label_mismatch: EDOS messages where the predicted label differs from the gold one.
EXAMPLES = {
    "counterspeech_v2": {
        "edos": ["sexism2022_english-10488", "sexism2022_english-15575", "sexism2022_english-17346"],
        "multiconan": ["multiconan-1256", "multiconan-1567", "multiconan-2496"],
        "edos_label_mismatch": ["sexism2022_english-11692", "sexism2022_english-18058", "sexism2022_english-3853"],
    },
    "counterspeech_v3": {
        "edos": ["sexism2022_english-3755", "sexism2022_english-6874", "sexism2022_english-11529"],
        "multiconan": ["multiconan-1448", "multiconan-2068", "multiconan-4486"],
        "edos_label_mismatch": ["sexism2022_english-14067", "sexism2022_english-14700", "sexism2022_english-7938"],
    },
}

LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                 "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(text: str) -> str:
    text = " ".join(str(text).split())
    return "".join(LATEX_SPECIAL.get(char, char) for char in text)


def count(value: int, total: int) -> str:
    """Math-mode content (without the $ delimiters): '335\\ (34.54\\%)'."""
    return f"{value}\\ ({100 * value / total:.2f}\\%)"


def holm(pvalues: dict) -> dict:
    """Holm-adjusted p-values (statsmodels) over all the tests shown in one table."""
    from statsmodels.stats.multitest import multipletests

    keys = [key for key, p in pvalues.items() if p is not None]
    if not keys:
        return {}
    adjusted = multipletests([pvalues[key] for key in keys], method="holm")[1]
    return dict(zip(keys, map(float, adjusted)))


def summary_pairs(summary: dict) -> list[tuple[str, str]]:
    """The judged pairs (A, B), in the order of judge_summary.json (that of the judge stage)."""
    return list(dict.fromkeys(tuple(name.split("|")[1:]) for name in summary["pairs"]))


def pairwise_table(summary: dict) -> str:
    rows = {(key, baseline, system): summary["pairs"][f"{key}|{baseline}|{system}"]
            for key, _ in DATASETS for baseline, system in summary_pairs(summary)
            if summary["pairs"].get(f"{key}|{baseline}|{system}", {}).get("messages")}
    adjusted = holm({name: row["sign_test_p"] for name, row in rows.items()})
    names = system_names(s for pair in summary_pairs(summary) for s in pair)
    sizes = {key: {row["messages"] for name, row in summary["pairs"].items() if name.startswith(key + "|")}
             for key, _ in DATASETS}
    size_text = ", ".join(f"{title}: {'/'.join(map(str, sorted(sizes[key])))} messages"
                          for key, title in DATASETS if sizes[key])
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{JudgeLM-7B pairwise evaluation of Gemma-4-E4B counter-speech, separated by dataset "
        rf"({size_text}). Every pair is judged in both presentation orders; per message the two "
        r"outcomes are combined (win 1, tie 0.5, loss 0) and a disagreement between orders counts as a tie. "
        r"The larger of System Wins and Baseline Wins is in bold. "
        rf"$^*$: sign test on wins vs.\ losses, $p<0.05$ after Holm correction over the {len(adjusted)} "
        r"comparisons in the table. " + label_note(f"{b}|{s}" for _, b, s in rows) + "}",
        r"\label{tab:pairwise-gemma-4-e4b-judgelm-7b}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrr}", r"\toprule",
        r"\textbf{Baseline} & \textbf{System} & \textbf{System Wins} & \textbf{Baseline Wins} & \textbf{Ties} \\",
    ]
    for key, title in DATASETS:
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\"]
        for baseline, system in summary_pairs(summary):
            row = rows.get((key, baseline, system))
            if row is not None:
                total = row["messages"]
                significant = adjusted.get((key, baseline, system), 1.0) < 0.05
                system_wins, baseline_wins = count(row["b_wins"], total), count(row["a_wins"], total)
                # The larger number of wins in bold (neither when they are equal).
                if row["b_wins"] > row["a_wins"]:
                    system_wins = rf"\mathbf{{{system_wins}}}"
                elif row["a_wins"] > row["b_wins"]:
                    baseline_wins = rf"\mathbf{{{baseline_wins}}}"
                if significant and row["b_wins"] > row["a_wins"]:
                    system_wins += "^*"
                elif significant:
                    baseline_wins += "^*"
                lines.append(f"{names[baseline]} & {names[system]} & ${system_wins}$ & ${baseline_wins}$ & "
                             f"${count(row['ties'], total)}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def combined_outcomes(judgments: list[dict]) -> dict:
    """(message id, system x, system y) -> x's points over both orders (1 win, 0.5 tie, 0 loss)."""
    points = defaultdict(float)
    for record in judgments:
        winner = record["judgment"]["winner"]
        a = record["system_a"]
        if winner == "tie":
            value = 0.5
        else:
            winning = record["response_1_strategy"] if winner == "response_1" else record["response_2_strategy"]
            value = 1.0 if winning == a else 0.0
        points[(record["id"], a, record["system_b"])] += value / 2
        points[(record["id"], record["system_b"], a)] += (1 - value) / 2
    return points


def examples_table(key: str, message_ids: list[str], generations: dict, points: dict) -> str:
    gold = key.startswith("edos")
    mismatch = key == "edos_label_mismatch"
    systems = {s for records in generations.values() for s in records}
    names = system_names(systems)
    with_gold = bool(systems & set(GOLD_OF))
    label_caption = (
        "EDOS label: the label predicted by the EDOS classifier (used by the (pred.) systems) and the "
        "gold annotation (used by the (gold) systems)." if gold and with_gold else
        "EDOS label: the label predicted by the EDOS classifier (used by the + EDOS systems) and the "
        "gold annotation." if gold else
        "EDOS label: predicted by the EDOS classifier and used by the + EDOS systems "
        "(Multi-Target CONAN has no EDOS annotation)."
    )
    subject = ("EDOS messages where the label predicted by the EDOS classifier differs from the gold "
               "annotation" if mismatch else f"{dict(DATASETS)[key]} messages where evidence cards helped")
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        rf"\caption{{Counter-speech generated by Gemma-4-E4B for {subject}. "
        r"In bold, the card-based systems preferred by JudgeLM-7B over both Zero-shot and RAG in both "
        r"presentation orders. " + label_caption + "}",
        rf"\label{{tab:examples-{key.replace('_', '-')}}}",
        r"\begin{tabularx}{\textwidth}{@{}p{0.2\textwidth}X@{}}", r"\toprule",
    ]
    for position, message_id in enumerate(message_ids):
        records = generations[message_id]
        first = records["zero_shot"]
        if mismatch and first["edos_label"].split()[0] == first["predicted_edos_label"].split()[0]:
            raise ValueError(f"{message_id}: predicted and gold labels coincide.")
        label_rows = [rf"\textbf{{EDOS label (pred.)}} & {tex(first['predicted_edos_label'])} \\"]
        if gold:
            label_rows.append(rf"\textbf{{EDOS label (gold)}} & {tex(first['edos_label'])} \\")
        winners = {system for system in CARD_SYSTEMS if system in records
                   and points[(message_id, system, "zero_shot")] == 1 and points[(message_id, system, "rag")] == 1}
        if not winners:
            raise ValueError(f"{message_id}: no card system beats both baselines in both orders.")
        if position:
            lines.append(r"\midrule[\heavyrulewidth]")
        lines += [rf"\textbf{{Hate speech}} & {tex(first['hateful_message'])} \\", *label_rows, r"\midrule",
                  r"\textbf{System} & \textbf{Generated counter-speech} \\"]
        for system in (s for s in STRATEGIES if s in records):
            text = tex(records[system]["generated_counter_speech"])
            name = names[system]
            if system in winners:
                lines.append(rf"\textbf{{{name}}} & \textbf{{{text}}} \\")
            else:
                lines.append(rf"{name} & {text} \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def order_agreement_table(summary: dict) -> str:
    """Agreement of JudgeLM with itself when the two responses are swapped."""
    def number(value):
        return "--" if value is None else f"{value:.2f}"

    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Agreement of JudgeLM-7B with itself across the two presentation orders of each pair "
        r"(outcome from the point of view of the first system: win, tie, loss). Exact: share of messages with "
        r"the same outcome in both orders; $\kappa$: Cohen's kappa; $\alpha$: Krippendorff's ordinal alpha; "
        r"$\rho$: Spearman correlation of the score differences; Flip: share of messages where each order "
        r"gives a clear but different winner.}",
        r"\label{tab:judgelm-order-agreement}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r"\textbf{System A} & \textbf{System B} & \textbf{n} & \textbf{Exact} & $\kappa$ & "
        r"$\alpha$ & $\rho$ & \textbf{Flip} \\",
    ]
    agreement = summary["order_agreement"]
    names = system_names(s for pair in summary_pairs(summary) for s in pair)
    for key, title in DATASETS:
        lines += [r"\midrule", rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\"]
        rows = [(a, b) for a, b in summary_pairs(summary) if f"{key}|{a}|{b}" in agreement] + [("all", None)]
        for a, b in rows:
            row = agreement[f"{key}|all pairs" if b is None else f"{key}|{a}|{b}"]
            shown = (r"\textit{All pairs}", "") if b is None else (names[a], names[b])
            if b is None:
                lines.append(r"\cmidrule(lr){1-8}")
            lines.append(f"{shown[0]} & {shown[1]} & {row['messages']} & {number(row['exact_agreement'])} & "
                         f"{number(row['cohen_kappa'])} & {number(row['krippendorff_alpha_ordinal'])} & "
                         f"{number(row['spearman_score_difference'])} & {number(row['opposite_winner_rate'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


# (field, header, higher is better: bold the best value)
METRIC_COLUMNS = (("rougeL", "ROUGE-L", True), ("bleu", "BLEU", True), ("bertscore", "BERTScore", True),
                  ("gen_len", "Length", False))


def metrics_table(summary: dict) -> str:
    """Automatic metrics per dataset and system, as in the COLING 2025 MCG shared task; '--' without references."""
    multiconan = summary["datasets"].get("multiconan", {})
    sizes = ", ".join(f"{name}: {summary['datasets'][key]['messages']}" for key, name in DATASETS
                      if key in summary["datasets"])
    header = " & ".join(rf"\textbf{{{name}}}" for _, name, _ in METRIC_COLUMNS)
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        rf"\caption{{Automatic metrics of Gemma-4-E4B counter-speech ({sizes} messages), computed as in the "
        r"COLING 2025 Multilingual Counterspeech Generation shared task: ROUGE-L (with stemming), corpus "
        r"BLEU-4, mean BERTScore F1 (bert-base-multilingual-cased) and mean length in words. "
        r"Reference-based metrics only for Multi-Target CONAN (--: EDOS has no reference counter-speech), with one "
        r"reference per message"
        + (f", drawn at random for the {multiconan['messages_with_several_references']} messages with several"
           if multiconan.get("messages_with_several_references") else "")
        + r". Best value per dataset in bold. "
        + label_note(s for data in summary["datasets"].values() for s in data["strategies"]) + "}",
        r"\label{tab:automatic-metrics}",
        r"\begin{tabular}{l" + "c" * len(METRIC_COLUMNS) + "}", r"\toprule",
        rf"\textbf{{System}} & {header} \\",
    ]
    names = system_names(s for data in summary["datasets"].values() for s in data["strategies"])
    for key, name in DATASETS:
        if key not in summary["datasets"]:
            continue
        rows = summary["datasets"][key]["strategies"]
        strategies = [s for s in STRATEGIES if s in rows]
        best = {field: max((rows[s][field] for s in strategies if rows[s][field] is not None), default=None)
                for field, _, bold in METRIC_COLUMNS if bold}
        lines += [r"\midrule", rf"\multicolumn{{{len(METRIC_COLUMNS) + 1}}}{{l}}{{\textit{{{name}}}}} \\"]
        for strategy in strategies:
            cells = []
            for field, _, bold in METRIC_COLUMNS:
                value = rows[strategy][field]
                if value is None:
                    cells.append("--")
                    continue
                cells.append(rf"\textbf{{{value:.3f}}}" if bold and value == best[field] else f"{value:.3f}")
            lines.append(f"{names[strategy]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


# (field, header, higher is better)
QUALITY_COLUMNS = (("rouge1", r"R-1$\uparrow$", True), ("rouge2", r"R-2$\uparrow$", True),
                   ("rougeL", r"R-L$\uparrow$", True), ("bertscore", r"BS$\uparrow$", True),
                   ("meteor", r"M$\uparrow$", True),
                   ("repetition_rate", r"RR$\downarrow$", False), ("distinct_1", r"Div-1$\uparrow$", True),
                   ("distinct_2", r"Div-2$\uparrow$", True), ("novelty", r"Nov$\uparrow$", True),
                   ("toxicity", r"T$\downarrow$", False), ("fsc_own", r"FSc$_{\text{own}}\uparrow$", True),
                   ("fsc_shared", r"FSc$_{\text{shared}}\uparrow$", True))
# Rows: zero-shot, then each RAG system followed by its card counterpart.
QUALITY_ORDER = ("zero_shot", "rag", "card_rag", "rag_label_query", "card_rag_label",
                 "rag_label_query_gen", "card_rag_label_gen")
QUALITY_NOTES = {
    "rouge1": r"R-1/R-2/R-L: ROUGE F1 (with stemming), BS: BERTScore F1 (bert-base-multilingual-cased), "
              r"M: METEOR, against one reference counter-narrative per message (Multi-Target CONAN only; --: "
              r"EDOS has no references)",
    "repetition_rate": r"RR: Repetition Rate over the responses of a system (1--4-grams, windows of 1000 tokens, "
                       r"mean of 5 random orders)",
    "distinct_1": r"Div-1/Div-2: distinct uni-/bigrams over the responses",
    "novelty": r"Nov: 1 $-$ highest word-level Jaccard similarity with the Multi-Target CONAN counter-narratives "
               r"for target WOMEN",
    "toxicity": r"T: Detoxify (unbiased)",
    "fsc_own": r"FSc$_{\text{own}}$: entailment (BART-large-MNLI) of each sentence by the best item of the "
               r"evidence given to the system, mean over sentences",
    "fsc_shared": r"FSc$_{\text{shared}}$: the same against the source paragraphs of the evidence of every "
                  r"system for that message",
}
V5_LABEL_NOTE = (r"+ EDOS: the EDOS label predicted by the EDOS classifier steers retrieval (RAG: the category "
                 r"and its definition are added to the query; Card-RAG: retrieval is restricted to the 15 cards "
                 r"of the label); + G: the category and its definition are also stated in the generation prompt.")


def quality_table(summary: dict, model: str) -> str:
    """Reference-free quality metrics (as in FIRE, Nath et al. 2026) per dataset and system; columns
    without any value (e.g. a Factuality Score version not computed) are left out."""
    datasets = summary["datasets"]
    columns = [c for c in QUALITY_COLUMNS
               if any(row.get(c[0]) is not None for rows in datasets.values() for row in rows.values())]
    sizes = ", ".join(f"{name}: {max(r['n'] for r in datasets[key].values())}" for key, name in DATASETS
                      if key in datasets)
    notes = "; ".join(QUALITY_NOTES[field] for field, _, _ in columns if field in QUALITY_NOTES)
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        rf"\caption{{Reference-free quality metrics of the {tex(model)} counter-speech ({sizes} messages). "
        rf"{notes}. Best value per dataset in bold. {V5_LABEL_NOTE}}}",
        r"\label{tab:quality-metrics}",
        r"\begin{tabular}{l" + "c" * len(columns) + "}", r"\toprule",
        r"\textbf{System} & " + " & ".join(header for _, header, _ in columns) + r" \\",
    ]
    names = system_names(s for rows in datasets.values() for s in rows)
    for key, name in DATASETS:
        if key not in datasets:
            continue
        rows = datasets[key]
        systems = [s for s in QUALITY_ORDER if s in rows] + sorted(set(rows) - set(QUALITY_ORDER))
        best = {}
        for field, _, higher in columns:
            values = [rows[s][field] for s in systems if rows[s].get(field) is not None]
            best[field] = (max if higher else min)(values) if values else None
        lines += [r"\midrule", rf"\multicolumn{{{len(columns) + 1}}}{{l}}{{\textit{{{name}}}}} \\"]
        for system in systems:
            cells = []
            for field, _, _ in columns:
                value = rows[system].get(field)
                cells.append("--" if value is None else
                             rf"\textbf{{{value:.3f}}}" if value == best[field] else f"{value:.3f}")
            lines.append(f"{names.get(system, tex(system))} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def write_quality_table(summary_path) -> None:
    """quality.tex next to quality_summary.json; the model name from the generations next to it."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    generations = summary_path.parent / "generations.jsonl"
    first = next(iter(read_jsonl(generations)), {}) if generations.exists() else {}
    if not first and (csv_path := summary_path.parent / "generations.csv").exists():  # counterspeech ablation
        import csv

        with csv_path.open(newline="", encoding="utf-8") as stream:
            first = next(csv.DictReader(stream), {})
    model = first.get("generation_model", "generated")
    model = {"google/gemma-4-E4B-it": "Gemma-4-E4B"}.get(model, model)
    out = summary_path.parent / "quality.tex"
    out.write_text(quality_table(summary, model), encoding="utf-8")
    print(f"Quality table written to {out}")


def main() -> None:
    import argparse
    import dataclasses
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, help="experiment folder (default: data/counterspeech_v5)")
    parser.add_argument("--quality", type=Path, help="quality_summary.json: write only its quality.tex, next to it")
    args = parser.parse_args()
    if args.quality:
        write_quality_table(args.quality.resolve())
        return
    config = ExperimentConfig()
    if args.output_dir:
        config = dataclasses.replace(config, output_dir=args.output_dir.resolve())
    summary = load_summary(config)
    generations = defaultdict(dict)
    for record in read_jsonl(config.generations_path):
        generations[record["id"]][record["generation_strategy"]] = record
    points = combined_outcomes(read_jsonl(config.judgments_path))
    out = config.output_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "judgelm_pairwise.tex").write_text(pairwise_table(summary), encoding="utf-8")
    if "order_agreement" in summary:
        (out / "judgelm_order_agreement.tex").write_text(order_agreement_table(summary), encoding="utf-8")
    examples = EXAMPLES.get(config.output_dir.name)
    if examples is None:
        print(f"No examples chosen for {config.output_dir.name} (EXAMPLES): example tables skipped.")
    for key, message_ids in (examples or {}).items():
        (out / f"examples_{key}.tex").write_text(examples_table(key, message_ids, generations, points),
                                                 encoding="utf-8")
    metrics = load_metrics(config)
    if metrics is not None:
        (out / "metrics.tex").write_text(metrics_table(metrics), encoding="utf-8")
    else:
        print("No metrics_summary.json yet: run the metrics stage for the metrics table.")
    if (config.output_dir / "quality_summary.json").exists():
        write_quality_table(config.output_dir / "quality_summary.json")
    print(f"Tables written to {out}")
    print(r"Preamble: \usepackage{booktabs,graphicx,tabularx}")


if __name__ == "__main__":
    main()
