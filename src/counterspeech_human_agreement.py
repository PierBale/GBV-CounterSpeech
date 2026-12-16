"""Inter-annotator agreement on the pairwise human evaluation (workbooks of counterspeech_human_eval.py
--generations: one sheet per dataset and comparison, answers A, B, Tie, Neither; A = CS1, B = CS2).

Each answer is mapped through the key to the preferred side of the comparison: "RAG" (first system
of the sheet name, e.g. RAG+EDOS), "Card-RAG" (second), "Tie" or "Neither"; so the A/B position does
not matter. Only the items answered by every annotator are used. Three label schemes:
  4-way      RAG / Card-RAG / Tie / Neither
  3-way      RAG / Card-RAG / no preference (Tie + Neither)
  neither    Neither vs any other answer (are both counter-speech judged bad?)
For each scheme, overall, per dataset and per sheet: items, observed agreement, Krippendorff's alpha
(nominal, krippendorff) and Cohen's kappa (scikit-learn; mean over annotator pairs when more than two),
with a 95% bootstrap interval (scipy, 2,000 resamples of the items) overall and per dataset. Also each
annotator's answer distribution and the 4-way confusion matrix (first two annotators).
Preferences, per sheet (comparison), per dataset and overall: for each annotator the counts of RAG /
Card-RAG / Tie / Neither and a two-sided exact sign test (scipy binomtest on the non-tied answers,
Card-RAG wins out of RAG + Card-RAG wins, H0 p = 0.5; Tie and Neither excluded; no correction for
multiple tests), and the items where all annotators gave the same answer, per answer. The dataset and
overall rows pool the three comparisons (same messages, different system pairs).
Writes to the annotations folder agreement.json (everything), agreement_items.csv (every item with every
answer and comment), agreement_results.md (the table per comparison, 4-way agreement) and agreement_results.tex
(the paper table: majority vote, agreement; no annotator names).

Run from src:
  python counterspeech_human_agreement.py ../data/counterspeech_v5/openrouter/qwen__qwen3-235b-a22b-2507__parasail/annotations
Annotator names come from the file names (pairwise_evaluation_<name>.xlsx); the key defaults to
<annotations>/../human_eval/pairwise_evaluation_key.csv (--key to change it).
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import krippendorff
import numpy as np
from scipy.stats import binomtest, bootstrap
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from counterspeech_human_eval import OPENROUTER_COMPARISONS, SHEET_DATASETS, SHEET_SYSTEMS, read_annotations

SIDES = ("RAG", "Card-RAG", "Tie", "Neither")
SCHEMES = {
    "4-way": lambda label: label,
    "3-way": lambda label: label if label in ("RAG", "Card-RAG") else "no preference",
    "neither": lambda label: "Neither" if label == "Neither" else "other",
}
# Sheet name -> (first system, second system) of its comparison.
SHEET_COMPARISON = {"_".join((dataset_name, *(SHEET_SYSTEMS[s] for s in systems))): systems
                    for dataset_name in SHEET_DATASETS.values() for systems in OPENROUTER_COMPARISONS}
BOOTSTRAP = {"n_resamples": 2000, "confidence_level": 0.95, "method": "percentile", "random_state": 0}


def side(record: dict) -> str:
    systems = SHEET_COMPARISON[record["sheet"]]
    preferred = record["preferred"]
    if preferred in ("tie", "neither"):
        return preferred.capitalize()
    return SIDES[systems.index(preferred)]


def load(paths: list[Path], key: Path) -> tuple[list[str], dict]:
    """Annotator names and (sheet, id) -> {"item": key row, annotator: (label, comments)}."""
    names, items = [], {}
    for path in paths:
        name = path.stem.removeprefix("pairwise_evaluation_")
        names.append(name)
        records, unanswered = read_annotations(path, key)
        if unanswered:
            print(f"{name}: {len(unanswered)} items unanswered, e.g. {unanswered[:3]}")
        for record in records:
            entry = items.setdefault((record["sheet"], record["id"]), {"item": record})
            entry[name] = (side(record), record["comments"])
    return names, items


def kappa(columns: list[np.ndarray], labels: list[str]) -> float:
    """Cohen's kappa, mean over the annotator pairs where it is defined (not when both annotators gave
    one and the same label to every item)."""
    with np.errstate(all="ignore"):
        values = [cohen_kappa_score(a, b, labels=labels) for a, b in combinations(columns, 2)
                  if len(set(a) | set(b)) > 1]
    return float(np.mean(values)) if values else float("nan")


def alpha(columns: list[np.ndarray], labels: list[str]) -> float:
    codes = {label: i for i, label in enumerate(labels)}
    data = np.array([[codes[value] for value in column] for column in columns], dtype=float)
    if len(np.unique(data)) < 2:  # a single label everywhere: alpha undefined
        return float("nan")
    return float(krippendorff.alpha(reliability_data=data, level_of_measurement="nominal"))


def observed(columns: list[np.ndarray]) -> float:
    return float(np.mean([np.mean(a == b) for a, b in combinations(columns, 2)]))


def scores(columns: list[np.ndarray], labels: list[str], with_ci: bool) -> dict:
    result = {"items": int(len(columns[0])), "observed_agreement": observed(columns),
              "krippendorff_alpha": alpha(columns, labels), "cohen_kappa": kappa(columns, labels)}
    if with_ci and len(columns[0]) > 1:
        for name, statistic in (("krippendorff_alpha", alpha), ("cohen_kappa", kappa)):
            with np.errstate(all="ignore"):
                distribution = bootstrap(columns, lambda *cols: statistic(list(cols), labels), paired=True,
                                         vectorized=False, **BOOTSTRAP).bootstrap_distribution
            # Resamples with a single label have an undefined coefficient (nan): left out.
            valid = distribution[~np.isnan(distribution)]
            result[f"{name}_ci95"] = [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]
            result[f"{name}_ci95_undefined_resamples"] = int(len(distribution) - len(valid))
    return result


def preferences(entries: list[dict], names: list[str]) -> dict:
    """Answer counts and sign test per annotator, and the answers shared by every annotator."""
    result = {"items": len(entries), "annotators": {}}
    for name in names:
        counts = {label: sum(e[name][0] == label for e in entries) for label in SIDES}
        decided = counts["RAG"] + counts["Card-RAG"]
        result["annotators"][name] = {
            "counts": counts,
            "sign_test_p": binomtest(counts["Card-RAG"], decided, 0.5).pvalue if decided else None}
    result["concordant"] = {label: sum(all(e[name][0] == label for name in names) for e in entries)
                            for label in SIDES}
    return result


def aggregate(entries: list[dict], names: list[str]) -> dict:
    """Per item, the answer of the annotators by majority (more than half of them, e.g. 3 of 4) and
    by plurality (the most frequent answer, if no other answer is as frequent); per rule the counts
    of RAG / Card-RAG / Tie / Neither / none (no majority) and the sign test on RAG vs Card-RAG."""
    from collections import Counter

    result = {}
    for rule in ("majority", "plurality"):
        labels = []
        for entry in entries:
            ranked = Counter(entry[name][0] for name in names).most_common()
            top, votes = ranked[0]
            if rule == "majority":
                labels.append(top if votes > len(names) / 2 else "none")
            else:
                labels.append(top if len(ranked) == 1 or ranked[1][1] < votes else "none")
        counts = {label: labels.count(label) for label in (*SIDES, "none")}
        decided = counts["RAG"] + counts["Card-RAG"]
        result[rule] = {"counts": counts,
                        "sign_test_p": binomtest(counts["Card-RAG"], decided, 0.5).pvalue if decided else None}
    return result


GROUP_ROWS = {"edos": ("**EDOS**", "tutti e tre i confronti"), "multiconan": ("**MTCo**", "tutti e tre i confronti"),
              "all": ("**Totale**", "tutti i confronti")}
GENERATOR_NAMES = {"qwen/qwen3-235b-a22b-2507": "Qwen3-235B-A22B-2507"}


def write_markdown(path: Path, summary: dict, names: list[str], generator: str) -> None:
    """agreement_results.md: one row per comparison, then per dataset and overall (4-way agreement)."""
    def signed(value: float) -> str:
        return f"{value:+.2f}".replace("-", "−")

    lines = ["# Human Evaluation RAG vs Card-RAG", "", f"- generator: {generator}", "", "## Risultati per confronto", "",
             "| Dataset | Confronto | n | " + " | ".join(f"{n}: RAG / Card-RAG / Tie / Neither" for n in names)
             + " | Concordi | Accordo | α | κ |",
             "|" + "---|" * (len(names) + 7)]
    sheets = [s for s in SHEET_COMPARISON if s in summary["preferences"]]
    groups = [g for g in GROUP_ROWS if g in summary["preferences"]]
    for group in [*sheets, *groups]:  # comparisons, then EDOS, MTCo and the total
        if group in SHEET_COMPARISON:
            first, second = SHEET_COMPARISON[group]
            dataset, comparison = group.split("_")[0], f"`{first}` vs `{second}`"
        else:
            dataset, comparison = GROUP_ROWS[group]
        p, s = summary["preferences"][group], summary["schemes"]["4-way"][group]
        cells = []
        for name in names:
            a = p["annotators"][name]
            pvalue = "–" if a["sign_test_p"] is None else f"{a['sign_test_p']:.2f}"
            cells.append(" / ".join(str(a["counts"][label]) for label in SIDES) + f" (p = {pvalue})")
        lines.append(f"| {dataset} | {comparison} | {p['items']} | " + " | ".join(cells)
                     + " | " + " / ".join(str(p["concordant"][label]) for label in SIDES)
                     + f" | {s['observed_agreement']:.2f} | {signed(s['krippendorff_alpha'])} | {signed(s['cohen_kappa'])} |")
    lines += ["", "## Aggregazione per maggioranza", "",
              f"| Dataset | Confronto | n | Maggioranza (> {len(names) // 2} su {len(names)}): "
              "RAG / Card-RAG / Tie / Neither / nessuna | Pluralità: RAG / Card-RAG / Tie / Neither / nessuna |",
              "|---|---|---|---|---|"]
    for group in [*sheets, *groups]:
        if group in SHEET_COMPARISON:
            first, second = SHEET_COMPARISON[group]
            dataset, comparison = group.split("_")[0], f"`{first}` vs `{second}`"
        else:
            dataset, comparison = GROUP_ROWS[group]
        cells = []
        for rule in ("majority", "plurality"):
            a = summary["aggregated"][group][rule]
            pvalue = "–" if a["sign_test_p"] is None else f"{a['sign_test_p']:.2f}"
            cells.append(" / ".join(str(a["counts"][label]) for label in (*SIDES, "none")) + f" (p = {pvalue})")
        lines.append(f"| {dataset} | {comparison} | {summary['preferences'][group]['items']} | " + " | ".join(cells) + " |")
    lines += ["", "Note:", "- alpha nominale", "- sign test",
              "- maggioranza: risposta data da più della metà degli annotatori; pluralità: risposta più frequente "
              "senza pareggi al primo posto; nessuna = item senza maggioranza (escluso dal sign test, come Tie e Neither)",
              ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_latex(path: Path, summary: dict, names: list[str], generator: str) -> None:
    """agreement_results.tex: the paper table, without annotator names. Per comparison, dataset and overall:
    the majority vote per item with its sign test, and the 4-way agreement (Krippendorff's alpha, mean
    pairwise Cohen's kappa)."""
    def signed(value: float) -> str:
        return "--" if np.isnan(value) else f"${value:+.2f}$"

    def pvalue(p) -> str:
        return "--" if p is None else ("$<$0.001" if p < 0.001 else f"{p:.2f}")

    sheets = [s for s in SHEET_COMPARISON if s in summary["preferences"]]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llc" + "c" * 6 + "cc}", r"\toprule",
             r" & & & \multicolumn{6}{c}{\textbf{Majority vote (items)}} & \multicolumn{2}{c}{\textbf{Agreement}} \\",
             r"\cmidrule(lr){4-9} \cmidrule(lr){10-11}",
             r"\textbf{Dataset} & \textbf{Comparison} & \textbf{n} & "
             r"RAG & Card & Tie & Neither & None & $p$ & $\alpha$ & $\kappa$ \\", r"\midrule"]

    def row(group: str, dataset: str, comparison: str) -> str:
        p, s, m = summary["preferences"][group], summary["schemes"]["4-way"][group], summary["aggregated"][group]["majority"]
        counts = {label: str(m["counts"][label]) for label in (*SIDES, "none")}
        if m["counts"]["Card-RAG"] != m["counts"]["RAG"]:  # the winner of RAG vs Card in bold (none if tied)
            winner = "Card-RAG" if m["counts"]["Card-RAG"] > m["counts"]["RAG"] else "RAG"
            counts[winner] = rf"\textbf{{{counts[winner]}}}"
        return (f"{dataset} & {comparison} & {p['items']} & " + " & ".join(counts.values())
                + f" & {pvalue(m['sign_test_p'])} & {signed(s['krippendorff_alpha'])} & {signed(s['cohen_kappa'])}" + r" \\")

    for dataset, title in SHEET_DATASETS.items():
        rows = [s for s in sheets if s.startswith(title + "_")]
        if not rows:
            continue
        for i, sheet in enumerate(rows):
            first, second = SHEET_COMPARISON[sheet]
            lines.append(row(sheet, title if i == 0 else "", f"{SHEET_SYSTEMS[first]} vs {SHEET_SYSTEMS[second]}"))
        if dataset in summary["preferences"]:
            lines.append(row(dataset, "", r"\textit{all three}"))
        lines.append(r"\midrule")
    if "all" in summary["preferences"]:
        lines.append(row("all", r"\textbf{All}", r"\textit{all comparisons}"))
    else:
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}",
              (rf"\caption{{Pairwise human evaluation of the counterspeech generated by {generator} with paragraph "
               rf"retrieval (RAG) and argument-card retrieval (Card): {len(names)} annotators, "
               rf"{summary['items']} items answered by all of them. +EDOS: predicted EDOS category in the retrieval "
               r"query; +G: also in the generation prompt. "
               r"Majority vote: answer given by more than half of the annotators (None: no majority); $p$: two-sided "
               r"exact sign test, Card vs RAG wins (Tie, Neither and None excluded); the higher of RAG and Card in bold. Agreement on the four answers: "
               r"Krippendorff's $\alpha$ (nominal) and Cohen's $\kappa$ (mean over the annotator pairs).}"),
              r"\label{tab:human-pairwise}", r"\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def generator_name(folder: Path) -> str:
    """Model of the generations (manifest.json next to the annotations folder), if any."""
    manifest = folder.parent / "manifest.json"
    if not manifest.exists():
        return folder.parent.name
    runs = json.loads(manifest.read_text(encoding="utf-8")).get("runs") or [{}]
    model = runs[0].get("model", folder.parent.name)
    return GENERATOR_NAMES.get(model, model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("annotations", type=Path, help="folder with pairwise_evaluation_<name>.xlsx (or the files)")
    parser.add_argument("--key", type=Path, help="default: <annotations>/../human_eval/pairwise_evaluation_key.csv")
    args = parser.parse_args()
    folder = args.annotations.resolve()
    paths = sorted(folder.glob("pairwise_evaluation_*.xlsx")) if folder.is_dir() else [folder]
    folder = folder if folder.is_dir() else folder.parent
    paths = [p for p in paths if not p.name.startswith("~$")]  # Excel lock files
    if len(paths) < 2:
        raise SystemExit(f"Need at least two annotated workbooks in {folder}, found {[p.name for p in paths]}.")
    key = (args.key or folder.parent / "human_eval" / "pairwise_evaluation_key.csv").resolve()
    names, items = load(paths, key)
    complete = {k: v for k, v in items.items() if all(name in v for name in names)}
    print(f"Annotators: {', '.join(names)}; items answered by all: {len(complete)} of {len(items)}")

    groups = {"all": list(complete)}
    for dataset in sorted({v["item"]["dataset"] for v in complete.values()}):
        groups[dataset] = [k for k, v in complete.items() if v["item"]["dataset"] == dataset]
    for sheet in SHEET_COMPARISON:
        if any(k[0] == sheet for k in complete):
            groups[sheet] = [k for k in complete if k[0] == sheet]

    summary = {"annotators": names, "key": str(key), "items": len(complete), "schemes": {}}
    for scheme, mapping in SCHEMES.items():
        labels = sorted({mapping(label) for label in SIDES})
        summary["schemes"][scheme] = {}
        for group, keys in groups.items():
            columns = [np.array([mapping(complete[k][name][0]) for k in keys]) for name in names]
            summary["schemes"][scheme][group] = scores(columns, labels, with_ci=group in ("all", "edos", "multiconan"))

    summary["preferences"] = {group: preferences([complete[k] for k in keys], names) for group, keys in groups.items()}
    summary["aggregated"] = {group: aggregate([complete[k] for k in keys], names) for group, keys in groups.items()}
    summary["distribution"] = {name: {label: sum(v[name][0] == label for v in complete.values()) for label in SIDES}
                               for name in names}
    first, second = names[:2]
    matrix = confusion_matrix([v[first][0] for v in complete.values()],
                              [v[second][0] for v in complete.values()], labels=list(SIDES))
    summary["confusion_4way"] = {"rows": first, "columns": second, "labels": list(SIDES), "matrix": matrix.tolist()}

    out = folder / "agreement.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(folder / "agreement_results.md", summary, names, generator_name(folder))
    write_latex(folder / "agreement_results.tex", summary, names, generator_name(folder))
    with (folder / "agreement_items.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sheet", "id", "dataset", "message_id", "agree_4way",
                         *[f"{n} {c}" for n in names for c in ("answer", "comment CS1", "comment CS2", "general comment")]])
        for (sheet, item_id), v in complete.items():
            answers = [v[name][0] for name in names]
            writer.writerow([sheet, item_id, v["item"]["dataset"], v["item"]["message_id"], len(set(answers)) == 1,
                             *[x for name in names for x in (v[name][0], *v[name][1])]])

    def fmt(value):
        return "  nan" if value != value else f"{value:+.2f}"

    for scheme in SCHEMES:
        print(f"\n{scheme}")
        print(f"  {'group':34} {'n':>4} {'agree':>6} {'alpha':>6} {'kappa':>6}  alpha 95% CI")
        for group, s in summary["schemes"][scheme].items():
            ci = s.get("krippendorff_alpha_ci95")
            print(f"  {group:34} {s['items']:4d} {s['observed_agreement']:6.2f} {fmt(s['krippendorff_alpha']):>6} "
                  f"{fmt(s['cohen_kappa']):>6}  " + (f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""))
    print("\nPreferences (RAG / Card-RAG / Tie / Neither; p = two-sided exact sign test, RAG vs Card-RAG):")
    for group, p in summary["preferences"].items():
        cells = []
        for name, a in p["annotators"].items():
            pvalue = "  -" if a["sign_test_p"] is None else f"{a['sign_test_p']:.2f}"
            cells.append(f"{name} " + "/".join(str(a["counts"][label]) for label in SIDES) + f" (p={pvalue})")
        concordant = "/".join(str(p["concordant"][label]) for label in SIDES)
        print(f"  {group:34} {p['items']:4d}  " + "  ".join(cells) + f"  concordant {concordant}")
    print("\nAnswers per annotator:")
    for name, counts in summary["distribution"].items():
        print(f"  {name:10} " + "  ".join(f"{label} {count}" for label, count in counts.items()))
    print(f"\nConfusion (rows {first}, columns {second}; {', '.join(SIDES)}):")
    for label, row in zip(SIDES, matrix):
        print(f"  {label:9} " + " ".join(f"{x:4d}" for x in row))
    print(f"\nSaved {out}, {folder / 'agreement_items.csv'} and {folder / 'agreement_results.md'}")


if __name__ == "__main__":
    main()
