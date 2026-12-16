"""Ablation table of the CSEval judge scores, in the style of Table 7 of Damo et al. (arXiv 2510.12316):
rows grouped by factor (k, evidence type, EDOS label), columns the judged aspects (mean +- SD over the
counterspeeches) plus counterspeech and evidence length in tokens. One table per dataset.

Each row is a marginal mean: all the systems with that level, averaged over the other factors
(the design is full factorial, so every level of a factor holds the same mix of the others).
  k          k = 0 (k0, k0_edosG) and k = 1..5 (8 systems each: evidence x EDOS retrieval x EDOS generation)
  Evidence   paragraph / argument (card), k >= 1 (20 systems each)
  EDOS label none / generation / retrieval / both, k >= 1 (10 systems each; k = 0 has no retrieval)
Tests, paired on the messages (each message: mean score over the systems of a level): Friedman
(scipy.stats.friedmanchisquare) for k and EDOS, Wilcoxon signed-rank (scipy.stats.wilcoxon) for the
evidence type; Holm correction over the tests of a dataset (statsmodels multipletests, method "holm").
Tokens: tiktoken o200k_base for every generator (the generators' own counts are not comparable, and
Gemma's output_tokens are unreliable); evidence = the retrieved passages as given to the generator.

Reads <judge dir>/ablation/<generator>/scores.csv (cseval_luna.py ablation) and the generations.csv of
the generator; writes ablation_table.tex, ablation_table.md and ablation_table.json next to scores.csv.
Run from src (needs tiktoken >= 0.7 for o200k_base, and statsmodels):
  python cseval_ablation_table.py --generator qwen3-235b-a22b-2507
Two systems head to head (Wilcoxon on the paired scores, Holm over the aspects), written as
compare_<A>_vs_<B>.{tex,md,json}:
  python cseval_ablation_table.py --generator qwen3-235b-a22b-2507 --compare k4_paragraph_edosR k4_argument_edosR
On a run of selected systems (cseval_luna.py ablation --systems ...), add --scores-dir <its subfolder>.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
from scipy import stats
from statsmodels.stats.multitest import multipletests

# Repetition Rate and distinct-n as in the project's other counterspeech tables (no maintained library has them)
from unito_amazon.counterspeech_experiment.quality import distinct_n, repetition_rate

ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIR = ROOT / "data" / "cseval_glm-5.3-flash_relace_auto"
JUDGE_NAME = "GLM-5.3 Flash (Auto-CSEval)"
PASSAGES = ROOT / "data" / "context_relevance_ablation" / "passages.jsonl"
# Column names with the scale of cseval.aspects.SPECS (suitableness is 1-3).
ASPECTS = {"relevance": "Relevance (1--5)", "coherence": "Coherence (1--5)", "suitableness": "Suitableness (1--3)"}
DATASETS = {"edos": "EDOS", "multiconan": "MTCo"}
GENERATORS = {"qwen3-235b-a22b-2507": "Qwen3-235B-A22B-2507", "gemma-4-26b-a4b": "Gemma 4 26B-A4B",
              "qwen3.5-9b": "Qwen3.5-9B"}
# (group, test, [(label, row filter)])
GROUPS = [
    ("$k$", "Friedman", [(str(k), lambda f, k=k: f.k == k) for k in range(6)]),
    ("Evidence", "Wilcoxon", [("Paragraph", lambda f: (f.k > 0) & (f.evidence_type == "paragraph")),
                              ("Argument", lambda f: (f.k > 0) & (f.evidence_type == "argument"))]),
    ("EDOS label", "Friedman", [
        ("None", lambda f: (f.k > 0) & ~f.edos_retrieval & ~f.edos_generation),
        ("Generation", lambda f: (f.k > 0) & ~f.edos_retrieval & f.edos_generation),
        ("Retrieval", lambda f: (f.k > 0) & f.edos_retrieval & ~f.edos_generation),
        ("Both", lambda f: (f.k > 0) & f.edos_retrieval & f.edos_generation)]),
]


# Corpus-level metrics of the main table, over the counterspeeches of a system: (field, header, higher is better).
# RR (Cettolo et al., 2014): 1-4-grams, windows of 1000 tokens, mean of 5 random orders (seed 42);
# Div-1/Div-2 (Li et al., 2016): distinct uni-/bigrams over all the responses.
CORPUS_METRICS = (("repetition_rate", "RR", False), ("distinct_1", "Div-1", True), ("distinct_2", "Div-2", True))
CORPUS_SEED = 42
# Per-response metrics of the quality stage (counterspeech_experiment.py quality on a subset of the generations,
# ablation_subset.py), read from its quality_records.jsonl with --quality: (field, header, higher is better).
# FSc: NLI entailment (facebook/bart-large-mnli) of each sentence by its best premise, mean over the sentences;
# own = the evidence given to the system (none for zero-shot), shared = the source paragraphs of every system's
# evidence for that message. Tox: Detoxify "unbiased" toxicity.
QUALITY_METRICS = (("fsc_own", "FSc own", True), ("fsc_shared", "FSc shared", True), ("toxicity", "Tox", False))
# Main table (--main): baselines, our system and its ablations, one system per row ({k} = --k).
MAIN_ROWS = [
    ("Baselines", "Zero-shot", "k0"),
    ("Baselines", "RAG", "k{k}_paragraph"),
    ("Ours", "Ours (card + EDOS)", "k{k}_argument_edosR"),
    ("Ablations", "Ours $-$ EDOS", "k{k}_argument"),
    ("Ablations", "Ours $-$ card", "k{k}_paragraph_edosR"),
    # Ours - EDOS - card would be k{k}_paragraph, the RAG baseline itself
]
MAIN_REFERENCE = "Ours (card + EDOS)"


def load(scores_dir: Path, generator: str, generations: Path | None, passages_path: Path) -> pd.DataFrame:
    scores = pd.read_csv(scores_dir / "scores.csv")
    generations = generations or ROOT / "data" / "counterspeech_ablation" / generator / "generations.csv"
    texts = pd.read_csv(generations, keep_default_na=False,
                        usecols=["source", "id", "system", "generated_counter_speech", "evidence_ids"])
    frame = scores.merge(texts, on=["source", "id", "system"], how="left", validate="one_to_one")
    if frame.generated_counter_speech.isna().any():
        raise SystemExit("Some scored counterspeeches are not in the generations file.")
    encoding = tiktoken.get_encoding("o200k_base")
    passages = {}
    with passages_path.open(encoding="utf-8") as stream:
        for line in stream:
            passage = json.loads(line)
            passages[passage["id"]] = passage["text"]
    frame["cs_tokens"] = [len(encoding.encode(text.strip())) for text in frame.generated_counter_speech]
    frame["evidence_tokens"] = [
        sum(len(encoding.encode(passages[i])) for i in ids.split("|")) if ids else np.nan
        for ids in frame.evidence_ids]
    return frame


def paired_test(frame: pd.DataFrame, levels: list, aspect: str, test: str) -> float:
    """p-value over the messages, each summarised by its mean score in every level of the group."""
    table = pd.concat({label: frame[keep(frame)].groupby("id")[aspect].mean() for label, keep in levels},
                      axis=1).dropna()
    columns = [table[label].to_numpy() for label, _ in levels]
    try:
        if test == "Wilcoxon":
            return float(stats.wilcoxon(*columns).pvalue)
        return float(stats.friedmanchisquare(*columns).pvalue)
    except ValueError:  # no differences at all
        return 1.0


def analyse(frame: pd.DataFrame) -> dict:
    result = {}
    for source, part in frame.groupby("source"):
        groups, pvalues = [], []
        for name, test, levels in GROUPS:
            rows = []
            for label, keep in levels:
                cell = part[keep(part)]
                rows.append({"label": label, "systems": int(cell.system.nunique()), "n": len(cell),
                             **{a: {"mean": float(cell[a].mean()), "sd": float(cell[a].std())} for a in ASPECTS},
                             "cs_tokens": float(cell.cs_tokens.mean()),
                             "evidence_tokens": None if cell.evidence_tokens.isna().all()
                             else float(cell.evidence_tokens.mean())})
            p = {a: paired_test(part, levels, a, test) for a in ASPECTS}
            pvalues += list(p.values())
            groups.append({"group": name, "test": test, "rows": rows, "p": p})
        adjusted = iter(multipletests(pvalues, method="holm")[1])
        for group in groups:
            group["p_holm"] = {a: float(next(adjusted)) for a in ASPECTS}
        result[source] = {"messages": int(part.id.nunique()), "systems": int(part.system.nunique()),
                          "split": "+".join(sorted(part.split.unique())),
                          "unparsed": {a: int(part[a].isna().sum()) for a in ASPECTS}, "groups": groups}
    return result


def compare(frame: pd.DataFrame, first: str, second: str) -> dict:
    """Two systems head to head on the same messages: per aspect, mean +- SD of each, the mean difference
    (second - first), wins / ties / losses of the second, and the Wilcoxon signed-rank test on the paired
    scores (zero differences dropped, scipy default), Holm-adjusted over the aspects of a dataset."""
    result = {}
    for source, part in frame.groupby("source"):
        paired = {s: part[part.system == s].set_index("id") for s in (first, second)}
        if any(p.empty for p in paired.values()):
            raise SystemExit(f"{first} or {second} has no scores on {source}.")
        ids = paired[first].index.intersection(paired[second].index)
        a, b = paired[first].loc[ids], paired[second].loc[ids]
        aspects, pvalues = {}, []
        for aspect in ASPECTS:
            keep = a[aspect].notna() & b[aspect].notna()
            x, y = a.loc[keep, aspect], b.loc[keep, aspect]
            diff = y - x
            # every difference zero: no evidence of a difference (scipy gives NaN or raises)
            p = float(stats.wilcoxon(x, y).pvalue) if (diff != 0).any() else 1.0
            pvalues.append(p)
            aspects[aspect] = {first: {"mean": float(x.mean()), "sd": float(x.std())},
                               second: {"mean": float(y.mean()), "sd": float(y.std())},
                               "difference": float(diff.mean()), "n": int(keep.sum()),
                               "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                               "losses": int((diff < 0).sum()), "p": p}
        for aspect, p in zip(ASPECTS, multipletests(pvalues, method="holm")[1]):
            aspects[aspect]["p_holm"] = float(p)
        result[source] = {"messages": len(ids), "aspects": aspects, "split": "+".join(sorted(part.split.unique())),
                          "cs_tokens": {first: float(a.cs_tokens.mean()), second: float(b.cs_tokens.mean())},
                          "evidence_tokens": {first: float(a.evidence_tokens.mean()),
                                              second: float(b.evidence_tokens.mean())}}
    return result


def compare_markdown(result: dict, first: str, second: str, generator: str, judge: str) -> str:
    lines = [f"# {first} vs {second}: {GENERATORS.get(generator, generator)}, giudice {judge}", ""]
    for source, data in result.items():
        excluded = data.get("excluded_ablation_messages", 0)
        note = f", esclusi i {excluded} messaggi dell'ablation" if excluded else ""
        lines += [f"## {DATASETS[source]} ({data['messages']} messaggi {data['split']}{note})", "",
                  f"| Aspetto | {first} | {second} | Δ ({second} − {first}) | vince / pari / perde | p (Wilcoxon) | p (Holm) |",
                  "|---|---|---|---|---|---|---|"]
        for aspect, row in data["aspects"].items():
            cells = [f"{row[s]['mean']:.2f} ± {row[s]['sd']:.2f}" for s in (first, second)]
            lines.append(f"| {ASPECTS[aspect].replace('--', '–')} | {cells[0]} | {cells[1]} | {row['difference']:+.2f} | "
                         f"{row['wins']} / {row['ties']} / {row['losses']} | {fmt_p(row['p'])} | {fmt_p(row['p_holm'])} |")
        lines.append(f"| CS tokens | {data['cs_tokens'][first]:.1f} | {data['cs_tokens'][second]:.1f} | | | | |")
        lines.append(f"| Evid. tokens | {data['evidence_tokens'][first]:.1f} | "
                     f"{data['evidence_tokens'][second]:.1f} | | | | |")
        lines.append("")
    lines += [f"Note: stessi messaggi per i due sistemi (un counterspeech per messaggio ciascuno). vince / pari / "
              f"perde: messaggi in cui {second} ha un punteggio più alto / uguale / più basso di {first}. Wilcoxon "
              "signed-rank appaiato (differenze nulle escluse), Holm sui 3 aspetti del dataset.", ""]
    return "\n".join(lines)


def compare_latex(result: dict, first: str, second: str, generator: str, judge: str) -> str:
    names = [s.replace("_", r"\_") for s in (first, second)]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llcccc}", r"\toprule",
             rf"\textbf{{Dataset}} & \textbf{{Aspect}} & \texttt{{{names[0]}}} & \texttt{{{names[1]}}} & "
             r"$\Delta$ & $p$ \\", r"\midrule"]
    for i, (source, data) in enumerate(result.items()):
        for j, (aspect, row) in enumerate(data["aspects"].items()):
            means = [row[s]["mean"] for s in (first, second)]
            cells = []
            for s, m in zip((first, second), means):
                text = f"{m:.2f} $\\pm$ {row[s]['sd']:.2f}"
                cells.append(rf"\textbf{{{text}}}" if round(m, 2) == round(max(means), 2) else text)
            label = f"{DATASETS[source]} ($n$={data['messages']})" if j == 0 else ""  # held out: see the caption
            lines.append(f"{label} & {ASPECTS[aspect].split(' (')[0]} & {cells[0]} & {cells[1]} & "
                         f"{row['difference']:+.2f} & {fmt_p(row['p_holm'])}" + r" \\")
        if i < len(result) - 1:
            lines.append(r"\midrule")
    splits = "/".join(sorted({d["split"] for d in result.values()}))
    if any(d.get("excluded_ablation_messages") for d in result.values()):
        splits += " messages not used in the ablation, i.e. held-out"
    lines += [r"\bottomrule", r"\end{tabular}",
              (rf"\caption{{{GENERATORS.get(generator, generator)}: \texttt{{{names[0]}}} vs "
               rf"\texttt{{{names[1]}}}, scored by {judge} on the same {splits} messages: mean $\pm$ SD, "
               rf"$\Delta$ = second $-$ first, $p$ = Wilcoxon signed-rank on the paired scores, Holm-adjusted "
               r"over the aspects of each dataset. Best per row in bold.}"),
              rf"\label{{tab:compare-{generator}-{first}-{second}}}", r"\end{table}", ""]
    return "\n".join(lines)


def main_table(frame: pd.DataFrame, k: int, quality: bool = False, corpus: bool = True) -> dict:
    """One row per system of MAIN_ROWS: mean +- SD per aspect, tokens, and the Wilcoxon signed-rank test of
    every row against our system on the same messages, Holm-adjusted over the rows x aspects of a dataset.
    quality: also the QUALITY_METRICS columns of the frame, tested the same way (their own Holm family)."""
    # the quality metrics actually computed (e.g. no FSc after quality --fsc none)
    metrics = tuple(m for m in QUALITY_METRICS if quality and frame[m[0]].notna().any())
    rows = [(section, label, system.format(k=k)) for section, label, system in MAIN_ROWS]
    reference = next(system for _, label, system in rows if label == MAIN_REFERENCE)
    result = {}
    for source, part in frame.groupby("source"):
        missing = [system for _, _, system in rows if system not in set(part.system)]
        if missing:
            raise SystemExit(f"No scores on {source} for {missing}: judge them first (cseval_luna.py ablation --systems ...)")
        ours = part[part.system == reference].set_index("id")
        entries, pvalues, quality_pvalues = [], [], []
        for section, label, system in rows:
            cell = part[part.system == system].set_index("id")
            entry = {"section": section, "label": label, "system": system, "n": len(cell),
                     **{a: {"mean": float(cell[a].mean()), "sd": float(cell[a].std())} for a in ASPECTS},
                     "cs_tokens": float(cell.cs_tokens.mean()),
                     "evidence_tokens": None if cell.evidence_tokens.isna().all() else float(cell.evidence_tokens.mean()),
                     "p": {}}
            texts = cell.generated_counter_speech.tolist()
            entry.update(repetition_rate=repetition_rate(texts, seed=CORPUS_SEED), distinct_1=distinct_n(texts, 1),
                         distinct_2=distinct_n(texts, 2), quality={}, p_quality={})
            for field, _, _ in metrics:
                values = cell[field].dropna()
                entry["quality"][field] = ({"mean": float(values.mean()), "sd": float(values.std()), "n": len(values)}
                                           if len(values) else None)
                if system != reference and len(values):
                    pair = pd.concat([cell[field], ours[field]], axis=1, keys=["x", "y"]).dropna()
                    p = float(stats.wilcoxon(pair.x, pair.y).pvalue) if (pair.x != pair.y).any() else 1.0
                    entry["p_quality"][field] = p
                    quality_pvalues.append(p)
            if system != reference:
                ids = cell.index.intersection(ours.index)
                for aspect in ASPECTS:
                    x, y = cell.loc[ids, aspect], ours.loc[ids, aspect]
                    keep = x.notna() & y.notna()
                    p = float(stats.wilcoxon(x[keep], y[keep]).pvalue) if (x[keep] != y[keep]).any() else 1.0
                    entry["p"][aspect] = p
                    pvalues.append(p)
            entries.append(entry)
        adjusted = iter(multipletests(pvalues, method="holm")[1]) if pvalues else iter([])
        for entry in entries:
            entry["p_holm"] = {a: float(next(adjusted)) for a in entry["p"]}
        adjusted = iter(multipletests(quality_pvalues, method="holm")[1]) if quality_pvalues else iter([])
        for entry in entries:
            entry["p_holm_quality"] = {f: float(next(adjusted)) for f in entry["p_quality"]}
        result[source] = {"messages": int(part.id.nunique()), "split": "+".join(sorted(part.split.unique())),
                          "reference": reference, "quality_metrics": [f for f, _, _ in metrics],
                          "corpus_metrics": [f for f, _, _ in CORPUS_METRICS] if corpus else [], "rows": entries}
    return result


def main_markdown(result: dict, generator: str, judge: str) -> str:
    lines = [f"# {GENERATORS.get(generator, generator)}: baseline, nostro sistema e ablation, giudice {judge}", ""]
    for source, data in result.items():
        lines += [f"## {DATASETS[source]} ({data['messages']} messaggi {data['split']})", "",
                  "| | Sistema | " + " | ".join(n.replace("--", "–") for n in ASPECTS.values())
                  + "".join(f" | {h} {'↑' if up else '↓'}" for _, h, up in corpus_columns(data) + quality_columns(data))
                  + " | CS tokens | Evid. tokens |",
                  "|---|---|" + "---|" * (len(ASPECTS) + len(corpus_columns(data)) + len(quality_columns(data)) + 2)]
        best_quality = quality_best(data)
        best = aspect_best(data)
        best_corpus = corpus_best(data)
        section = None
        for row in data["rows"]:
            cells = []
            for a in ASPECTS:
                text = mark(f"{row[a]['mean']:.2f} ± {row[a]['sd']:.2f}", round(row[a]["mean"], 2), best[a], False)
                if row["p_holm"].get(a, 1) < 0.05:
                    text += " *"
                cells.append(text)
            for field, _, _ in corpus_columns(data):
                text = f"{row[field]:.3f}"
                cells.append(mark(text, round(row[field], 3), best_corpus[field], False))
            for field, _, _ in quality_columns(data):
                value = row["quality"].get(field)
                if value is None:
                    cells.append("–")
                    continue
                text = f"{value['mean']:.3f}"
                text = mark(text, round(value["mean"], 3), best_quality[field], False)
                cells.append(text + (" *" if row["p_holm_quality"].get(field, 1) < 0.05 else ""))
            evidence = "–" if row["evidence_tokens"] is None else f"{row['evidence_tokens']:.1f}"
            label = row["label"].replace("$-$", "−")
            lines.append(f"| {row['section'] if row['section'] != section else ''} | {label} (`{row['system']}`) | "
                         + " | ".join(cells) + f" | {row['cs_tokens']:.1f} | {evidence} |")
            section = row["section"]
        lines.append("")
    lines += ["Note: media ± SD sui counterspeech (un sistema per riga, k fisso). * = diverso dal nostro sistema "
              "(Wilcoxon signed-rank appaiato sui messaggi, p < 0.05 dopo Holm su righe × aspetti del dataset). "
              + ("RR (Repetition Rate, Cettolo et al. 2014: 1–4-grammi, finestre di 1000 token, media di 5 ordini "
                 "casuali) e Div-1/Div-2 (n-grammi distinti / totali, Li et al. 2016) sono calcolati sull'insieme dei "
                 "counterspeech del sistema: un valore per sistema, senza test. "
                 if any(d.get("corpus_metrics") for d in result.values()) else "")
              + ("FSc own / FSc shared (NLI, facebook/bart-large-mnli: entailment di ogni frase da parte della "
                 "premessa migliore, media sulle frasi; own = l'evidenza data al sistema, assente per lo zero-shot; "
                 "shared = i paragrafi di origine dell'evidenza di tutti i sistemi per quel messaggio) e Tox "
                 "(Detoxify unbiased): media sui counterspeech; * = diverso dal nostro sistema (Wilcoxon appaiato, "
                 "Holm su righe × queste metriche). " if any(d.get("quality_metrics") for d in result.values()) else "")
              + "Token: tiktoken o200k_base. Grassetto = migliore per colonna, sottolineato = secondo migliore.", ""]
    return "\n".join(lines)


def quality_columns(data: dict) -> list[tuple]:
    return [m for m in QUALITY_METRICS if m[0] in data.get("quality_metrics", [])]


def top_two(values, up: bool) -> tuple:
    """Best and second-best distinct value (rounded as shown); ties share the rank, None if no second value."""
    ranked = sorted(set(values), reverse=up)
    return ranked[0], (ranked[1] if len(ranked) > 1 else None)


def mark(text: str, value: float, ranks: tuple, latex: bool) -> str:
    """Bold the best value of a column, underline the second best."""
    if value == ranks[0]:
        return rf"\textbf{{{text}}}" if latex else f"**{text}**"
    if value == ranks[1]:
        return rf"\underline{{{text}}}" if latex else f"<u>{text}</u>"
    return text


def aspect_best(data: dict) -> dict:
    """Best and second-best mean of each aspect over the rows, rounded as shown."""
    return {a: top_two([round(r[a]["mean"], 2) for r in data["rows"]], True) for a in ASPECTS}


def quality_best(data: dict) -> dict:
    """Best and second-best mean of each quality metric over the rows, rounded as shown (toxicity: lowest)."""
    best = {}
    for field, _, up in quality_columns(data):
        values = [round(r["quality"][field]["mean"], 3) for r in data["rows"] if r["quality"].get(field)]
        best[field] = top_two(values, up)
    return best


def corpus_columns(data: dict) -> list[tuple]:
    return [m for m in CORPUS_METRICS if m[0] in data.get("corpus_metrics", [])]


def corpus_best(data: dict) -> dict:
    """Best and second-best value of each corpus-level metric over the rows, rounded as shown (RR: lowest)."""
    return {field: top_two([round(r[field], 3) for r in data["rows"]], up) for field, _, up in corpus_columns(data)}


def main_latex(result: dict, generator: str, judge: str) -> str:
    out = []
    for source, data in result.items():
        lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
                 r"\begin{tabular}{l" + "c" * (len(ASPECTS) + len(corpus_columns(data)) + len(quality_columns(data)) + 2) + "}",
                 r"\toprule",
                 r"\textbf{System} & " + " & ".join(rf"\textbf{{{n}}}" for n in ASPECTS.values())
                 + "".join(rf" & \textbf{{{h}}}$\{'uparrow' if up else 'downarrow'}$"
                           for _, h, up in corpus_columns(data) + quality_columns(data))
                 + r" & \textbf{CS Tokens} & \textbf{Evid. Tokens} \\", r"\midrule"]
        best = aspect_best(data)
        best_corpus = corpus_best(data)
        best_quality = quality_best(data)
        section = None
        for row in data["rows"]:
            if section is not None and row["section"] != section:
                lines.append(r"\midrule")
            section = row["section"]
            cells = []
            for a in ASPECTS:
                text = mark(f"{row[a]['mean']:.2f} $\\pm$ {row[a]['sd']:.2f}", round(row[a]["mean"], 2), best[a], True)
                if row["p_holm"].get(a, 1) < 0.05:
                    text += r"$^{*}$"
                cells.append(text)
            for field, _, _ in corpus_columns(data):
                text = f"{row[field]:.3f}"
                cells.append(mark(text, round(row[field], 3), best_corpus[field], True))
            for field, _, _ in quality_columns(data):
                value = row["quality"].get(field)
                if value is None:
                    cells.append("--")
                    continue
                text = f"{value['mean']:.3f}"
                text = mark(text, round(value["mean"], 3), best_quality[field], True)
                cells.append(text + (r"$^{*}$" if row["p_holm_quality"].get(field, 1) < 0.05 else ""))
            evidence = "--" if row["evidence_tokens"] is None else f"{row['evidence_tokens']:.1f}"
            lines.append(f"{row['label']} & " + " & ".join(cells) + f" & {row['cs_tokens']:.1f} & {evidence}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  (rf"\caption{{Counterspeech generated by {GENERATORS.get(generator, generator)} on {DATASETS[source]} "
                   rf"({data['messages']} {data['split']} messages), scored by {judge}: mean $\pm$ SD over the "
                   r"counterspeeches. Zero-shot: no retrieval; RAG: retrieved paragraphs; Ours: retrieved argument "
                   r"cards, with the predicted EDOS category in the retrieval query; ablations remove the EDOS "
                   r"category or the cards (paragraphs instead; removing both gives RAG). Same number of retrieved "
                   r"passages for every "
                   r"retrieval system. $^{*}$: different from Ours (Wilcoxon signed-rank on the paired messages, "
                   r"$p < 0.05$ after Holm correction over the rows and aspects). "
                   + (r"RR: Repetition Rate "
                      r"\citep{cettolo-etal-2014-repetition} over the counterspeeches of a system (1--4-grams, windows "
                      r"of 1000 tokens, mean of 5 random orders); Div-1/Div-2: distinct uni-/bigrams over the "
                      r"counterspeeches \citep{li-etal-2016-diversity}; one value per system, no test. "
                      if data.get("corpus_metrics") else "")
                   + (r"FSc own / FSc shared: NLI entailment (BART-large-MNLI) of each sentence by its best premise, "
                      r"mean over the sentences; own = the evidence given to the system (none for zero-shot), "
                      r"shared = the source paragraphs of every system's evidence for that message. Tox: Detoxify "
                      r"(unbiased). FSc and Tox: mean over the counterspeeches, $^{*}$ as above (own Holm family). "
                      if data.get("quality_metrics") else "")
                   + r"Tokens: o200k\_base. Best per column in bold, second best underlined.}"),
                  rf"\label{{tab:main-{generator}-{source}}}", r"\end{table*}", ""]
        out.append("\n".join(lines))
    return "\n".join(out)


def relabel(result: dict, set_name: str | None) -> dict:
    """The name of the message set shown in the tables (default: the splits of the generations)."""
    for data in result.values():
        data["split"] = set_name or data["split"]
    return result


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def latex(result: dict, generator: str, judge: str) -> str:
    out = []
    for source, data in result.items():
        lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
                 r"\begin{tabular}{llccccc}", r"\toprule",
                 r"\textbf{Group} & \textbf{Setting} & " + " & ".join(rf"\textbf{{{n}}}" for n in ASPECTS.values())
                 + r" & \textbf{CS Tokens} & \textbf{Evid. Tokens} \\", r"\midrule"]
        for i, group in enumerate(data["groups"]):
            best = {a: max(round(r[a]["mean"], 2) for r in group["rows"]) for a in ASPECTS}
            for j, row in enumerate(group["rows"]):
                cells = []
                for a in ASPECTS:
                    text = f"{row[a]['mean']:.2f} $\\pm$ {row[a]['sd']:.2f}"
                    cells.append(rf"\textbf{{{text}}}" if round(row[a]["mean"], 2) == best[a] else text)
                evidence = "--" if row["evidence_tokens"] is None else f"{row['evidence_tokens']:.1f}"
                lines.append(f"{group['group'] if j == 0 else ''} & {row['label']} & " + " & ".join(cells)
                             + f" & {row['cs_tokens']:.1f} & {evidence}" + r" \\")
            lines.append(rf" & \textit{{$p$ ({group['test']})}} & "
                         + " & ".join(rf"\textit{{{fmt_p(group['p_holm'][a])}}}" for a in ASPECTS) + r" & & \\")
            if i < len(data["groups"]) - 1:
                lines.append(r"\midrule")
        name = GENERATORS.get(generator, generator)
        lines += [r"\bottomrule", r"\end{tabular}",
                  (rf"\caption{{Ablation of the counterspeech generated by {name} on {DATASETS[source]} "
                   rf"({data['messages']} {data['split']} messages, every system), scored by {judge}: mean $\pm$ SD "
                   r"over the counterspeeches. Each row averages all the systems with that setting over the "
                   r"other factors ($k$ = 0: no retrieval, 2 systems; $k$ = 1--5: 8 systems each; Evidence "
                   r"and EDOS label: $k \geq 1$ only, 20 and 10 systems per row). EDOS label: the predicted "
                   r"EDOS category used in retrieval, in the generation prompt, in both or in neither. $p$: "
                   r"paired test over the messages (mean score of each message per setting), "
                   r"Holm-adjusted over the tests of the table. Tokens: o200k\_base; evidence "
                   r"= the retrieved passages given to the generator. Best results per group in bold.}"),
                  rf"\label{{tab:ablation-{generator}-{source}}}", r"\end{table*}", ""]
        out.append("\n".join(lines))
    return "\n".join(out)


def markdown(result: dict, generator: str, judge: str) -> str:
    lines = [f"# Ablation: {GENERATORS.get(generator, generator)}, giudice {judge}", ""]
    for source, data in result.items():
        lines += [f"## {DATASETS[source]} ({data['messages']} messaggi {data['split']}, {data['systems']} sistemi)", "",
                  "| Gruppo | Setting | " + " | ".join(n.replace("--", "–") for n in ASPECTS.values()) + " | CS tokens | Evid. tokens | n |",
                  "|---|---|" + "---|" * (len(ASPECTS) + 3)]
        for group in data["groups"]:
            best = {a: max(round(r[a]["mean"], 2) for r in group["rows"]) for a in ASPECTS}
            for j, row in enumerate(group["rows"]):
                cells = [(f"**{row[a]['mean']:.2f} ± {row[a]['sd']:.2f}**" if round(row[a]["mean"], 2) == best[a]
                          else f"{row[a]['mean']:.2f} ± {row[a]['sd']:.2f}") for a in ASPECTS]
                evidence = "–" if row["evidence_tokens"] is None else f"{row['evidence_tokens']:.1f}"
                lines.append(f"| {group['group'].replace('$', '') if j == 0 else ''} | {row['label']} | "
                             + " | ".join(cells) + f" | {row['cs_tokens']:.1f} | {evidence} | {row['n']} |")
            lines.append(f"| | *p ({group['test']}, Holm)* | "
                         + " | ".join(f"*{fmt_p(group['p_holm'][a])}*" for a in ASPECTS) + " | | | |")
        lines += ["", f"Punteggi non letti: {data['unparsed']}", ""]
    lines += ["Note: ogni riga è la media su tutti i sistemi con quel setting (media sugli altri fattori); "
              "Evidence ed EDOS label solo k ≥ 1. p: Friedman (k, EDOS) o Wilcoxon (Evidence) appaiati sui "
              "messaggi, corretti con Holm sui 9 test del dataset. Token: tiktoken o200k_base.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge-dir", type=Path, default=JUDGE_DIR)
    parser.add_argument("--judge-name", default=JUDGE_NAME)
    parser.add_argument("--generator", default="qwen3-235b-a22b-2507")
    parser.add_argument("--generations", type=Path, help="default data/counterspeech_ablation/<generator>/generations.csv")
    parser.add_argument("--passages", type=Path, default=PASSAGES, help="the retrieval passages of the ablation")
    parser.add_argument("--scores-dir", type=Path, help="folder of scores.csv, where the outputs go too; default "
                        "<judge dir>/ablation/<generator> (a run with --systems has its own subfolder)")
    parser.add_argument("--compare", nargs=2, metavar=("SYSTEM_A", "SYSTEM_B"),
                        help="instead of the table, compare two systems head to head "
                             "(e.g. k4_paragraph_edosR k4_argument_edosR)")
    parser.add_argument("--exclude-ablation", action="store_true",
                        help="with --compare: drop the messages of the ablation table (message_ids of "
                             "<judge dir>/ablation/<generator>/summary.json); outputs get the suffix _heldout")
    parser.add_argument("--main", action="store_true", help="instead of the ablation table: baselines, our system "
                        "and its ablations, one system per row (MAIN_ROWS), written as main_table[_<split>].{tex,md,json}")
    parser.add_argument("--k", type=int, default=4, help="--main: number of retrieved passages of the systems")
    parser.add_argument("--split", help="use only the scores of this split (e.g. dev)")
    parser.add_argument("--quality", type=Path, help="--main: quality_records.jsonl of the quality stage on the "
                        "same messages (ablation_subset.py + counterspeech_experiment.py quality): adds FSc and toxicity")
    parser.add_argument("--judge-only", action="store_true", help="--main: only the judge's aspects (no RR, "
                        "Div-1/2, FSc or toxicity), written as main_table[_<split>]_judge.{tex,md,json}")
    parser.add_argument("--set-name", help="name of the message set in titles and captions (e.g. test), instead of the "
                        "splits of generations.csv (for MTCo the old dev/test division)")
    args = parser.parse_args()

    out = args.scores_dir or args.judge_dir / "ablation" / args.generator
    frame = load(out, args.generator, args.generations, args.passages)
    if args.split:
        frame = frame[frame.split == args.split]
        if frame.empty:
            raise SystemExit(f"No scores on the split {args.split} in {out / 'scores.csv'}")
    if args.main:
        if args.quality:
            records = pd.read_json(args.quality, lines=True, dtype={"id": str})
            records = records[["source", "id", "system", *(f for f, _, _ in QUALITY_METRICS)]]
            frame = frame.astype({"id": str}).merge(records, on=["source", "id", "system"], how="left",
                                                     validate="one_to_one")
            used = frame.system.isin([s.format(k=args.k) for _, _, s in MAIN_ROWS])
            if frame.loc[used, "toxicity"].isna().any():
                raise SystemExit(f"{args.quality} lacks some (message, system) of the table")
        result = relabel(main_table(frame, args.k, quality=bool(args.quality) and not args.judge_only,
                                    corpus=not args.judge_only), args.set_name)
        stem = out / f"main_table{'_' + args.split if args.split else ''}{'_judge' if args.judge_only else ''}"
        stem.with_suffix(".json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        stem.with_suffix(".md").write_text(main_markdown(result, args.generator, args.judge_name), encoding="utf-8")
        stem.with_suffix(".tex").write_text(main_latex(result, args.generator, args.judge_name), encoding="utf-8")
        print(f"Written {stem.name}.tex, .md and .json in {out}")
        return
    if args.compare:
        first, second = args.compare
        excluded = {}
        if args.exclude_ablation:  # held-out messages only: not the ones used to choose the configuration
            summary = json.loads((args.judge_dir / "ablation" / args.generator / "summary.json").read_text(encoding="utf-8"))
            chosen = {(source, str(i)) for source, ids in summary["message_ids"].items() for i in ids}
            drop = [(source, str(i)) in chosen for source, i in zip(frame.source, frame.id)]
            excluded = frame[drop].groupby("source").id.nunique().to_dict()
            frame = frame[[not d for d in drop]]
        result = relabel(compare(frame, first, second), args.set_name)
        for source, data in result.items():
            data["excluded_ablation_messages"] = int(excluded.get(source, 0))
        stem = out / f"compare_{first}_vs_{second}{'_heldout' if args.exclude_ablation else ''}"
        stem.with_suffix(".json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        stem.with_suffix(".tex").write_text(compare_latex(result, first, second, args.generator, args.judge_name),
                                            encoding="utf-8")
        stem.with_suffix(".md").write_text(compare_markdown(result, first, second, args.generator, args.judge_name),
                                           encoding="utf-8")
        print(f"Written {stem.name}.tex, .md and .json in {out}")
        return
    result = relabel(analyse(frame), args.set_name)
    (out / "ablation_table.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / "ablation_table.tex").write_text(latex(result, args.generator, args.judge_name), encoding="utf-8")
    (out / "ablation_table.md").write_text(markdown(result, args.generator, args.judge_name), encoding="utf-8")
    print(f"Written ablation_table.tex, .md and .json in {out}")


if __name__ == "__main__":
    main()
