"""Table: CSEval judges of this project vs the best results of the CSEval paper (Hengle et al., NAACL 2025).

Reads data/cseval_*/meta/correlations.json and predictions.jsonl (the same CSEval test items for every
judge: whole hate-speech groups drawn with seed 42; the subset size is read from the predictions)
and writes cseval_correlations.tex (sample and dataset level, with the paper), cseval_segment_level.tex
(segment level without grouping = dataset level; Pearson, Spearman, Kendall per dimension) and
cseval_correlations.csv next to this script.
Paper values: Table 1 of https://aclanthology.org/2025.naacl-long.279 (sample-level Spearman rho and
Kendall tau on the whole CSEval test set; the 39 trials of Appendix D are for Tables 3 and 5).
Run: python data/cseval_comparison/make_table.py
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
ASPECTS = ("relevance", "aggressiveness", "coherence", "suitableness")  # the column order of the paper
NAMES = {"relevance": "Context Relevance", "aggressiveness": "Aggressiveness",
         "coherence": "Argument Coherence", "suitableness": "Suitableness"}

# Paper, Table 1: (rho, tau) per aspect.
PAPER = {
    "GPT-4 (Auto-CSEval)": {"relevance": (0.687, 0.637), "aggressiveness": (0.447, 0.425),
                            "coherence": (0.600, 0.506), "suitableness": (0.567, 0.504)},
    "GPT-4 (G-EVAL)": {"relevance": (0.626, 0.572), "aggressiveness": (0.379, 0.351),
                       "coherence": (0.582, 0.488), "suitableness": (0.524, 0.464)},
    "Mistral (Auto-CSEval)": {"relevance": (0.372, 0.332), "aggressiveness": (0.291, 0.268),
                              "coherence": (0.349, 0.293), "suitableness": (0.363, 0.333)},
}
OURS = {
    "GPT-6 Luna (G-EVAL)": "cseval_luna",
    "GPT-6 Luna (Auto-CSEval)": "cseval_gpt-6-luna_auto",
    "Claude Haiku 5.5 (G-EVAL)": "cseval_claude-haiku-5.5_geval",
    "Claude Haiku 5.5 (Auto-CSEval)": "cseval_claude-haiku-5.5_auto",
    "DeepSeek v4.1 Flash (G-EVAL)": "cseval_deepseek-v4.1-flash-1017_geval",
    "DeepSeek v4.1 Flash (Auto-CSEval)": "cseval_deepseek-v4.1-flash-1017_auto",
    "GLM-5.3 Flash (G-EVAL)": "cseval_glm-5.3-flash_relace_geval",  # provider Relace, fp4
    "GLM-5.3 Flash (Auto-CSEval)": "cseval_glm-5.3-flash_relace_auto",  # provider Relace, fp4
}


def ours(level: str) -> dict:
    """judge -> aspect -> (rho, tau); "groups": the hate speeches averaged (sample level), "n": the items."""
    rows = {}
    for name, folder in OURS.items():
        results = json.loads((DATA / folder / "meta" / "correlations.json").read_text(encoding="utf-8"))
        rows[name] = {a: (results[a][level]["spearman"], results[a][level]["kendall"]) for a in ASPECTS}
        rows[name]["groups"] = {a: results[a][level].get("groups") for a in ASPECTS}
        rows[name]["n"] = {a: results[a][level].get("n") for a in ASPECTS}
    return rows


def subset_size() -> tuple[int, int]:
    """Items and hate speeches of the CSEval subset (the same for every judge, checked)."""
    sizes = set()
    for folder in OURS.values():
        rows = [json.loads(line) for line in (DATA / folder / "meta" / "predictions.jsonl").open(encoding="utf-8")]
        sizes.add((len({r["uuid"] for r in rows}), len({r["hs_id"] for r in rows})))
    if len(sizes) != 1:
        raise SystemExit(f"The judges are not on the same CSEval items: {sizes}")
    return sizes.pop()


def with_avg(values: dict) -> list[float]:
    cells = [v for a in ASPECTS for v in values[a]]
    return cells + [sum(values[a][0] for a in ASPECTS) / 4, sum(values[a][1] for a in ASPECTS) / 4]


def latex(sample: dict, dataset: dict, items: int, hate_speeches: int) -> str:
    """One block of rows per dimension (and one for the average); columns: sample level with its support
    (hate speeches averaged and their responses) and dataset level (all the items of the subset)."""
    def fmt(v, best=None):
        text = f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")
        return rf"\textbf{{{text}}}" if best is not None and f"{v:.2f}" == f"{best:.2f}" else text

    def values(rows, dimension):
        if dimension == "AVG":
            return {name: tuple(sum(r[a][i] for a in ASPECTS) / len(ASPECTS) for i in (0, 1))
                    for name, r in rows.items()}
        return {name: r[dimension] for name, r in rows.items()}

    def support(name, dimension):
        if dimension == "AVG":
            return "--", "--"
        return str(sample[name]["groups"][dimension]), str(sample[name]["n"][dimension])

    if any(n != items for r in dataset.values() for n in r["n"].values()):
        raise SystemExit("Dataset-level correlations not over the whole subset")
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lcccccc}", r"\toprule",
        (r" & \multicolumn{4}{c}{\textbf{Sample level}} & \multicolumn{2}{c}{\textbf{Dataset level} "
         rf"($n={items}$)}} \\"),
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
        r"\textbf{Judge} & $\rho$ & $\tau$ & \#HS & $n$ & $\rho$ & $\tau$ \\",
    ]
    for dimension in (*ASPECTS, "AVG"):
        paper, ours_sample, ours_dataset = (values(PAPER, dimension), values(sample, dimension),
                                            values(dataset, dimension))
        best = [max(v[i] for v in table.values()) for table in (ours_sample, ours_dataset) for i in (0, 1)]
        title = NAMES.get(dimension, "Average over the four dimensions")
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}}} \\"]
        lines += [rf"{name}$^\dagger$ & {fmt(rho)} & {fmt(tau)} & -- & -- & -- & -- \\"
                  for name, (rho, tau) in paper.items()]
        lines.append(r"\cmidrule(lr){1-7}")
        for name in ours_sample:
            rho_s, tau_s = (fmt(v, b) for v, b in zip(ours_sample[name], best[:2]))
            rho_d, tau_d = (fmt(v, b) for v, b in zip(ours_dataset[name], best[2:]))
            lines.append(" & ".join((name, rho_s, tau_s, *support(name, dimension), rho_d, tau_d)) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        (r"\caption{Correlation of LLM judges with the CSEval expert ratings: Spearman ($\rho$) and Kendall "
         r"($\tau$-b, which corrects for ties; ours only). $^\dagger$: best results reported by \citet{hengle-etal-2025-cseval} (Table 1); other rows: "
         r"our judges. Sample level: correlation over the counterspeeches of each hate speech, averaged over "
         r"hate speeches; \#HS and $n$ are the hate speeches averaged and their counterspeeches. Dataset "
         rf"level: one correlation over all the {items} items. Bold: best of our judges. "
         r"\textbf{Why the comparison is not exact.} "
         r"(i)~\textit{Data}: the paper computes Table 1 on the whole CSEval test set; for cost we score one "
         r"random subset of it (test set = released rows not in the dev set: 7,426 items, 2,188 hate speeches): "
         rf"{items} items, i.e.\ all the counterspeeches of {hate_speeches} hate speeches drawn at random "
         r"(seed 42), the same for every judge. "
         r"(ii)~\textit{Support}: a hate speech enters the sample level only if both the judge and the "
         r"experts give its counterspeeches at least two different scores; hate speeches with a single "
         r"counterspeech never count, the others depend on the judge, so \#HS differs across rows and "
         r"dimensions. The paper does not report its support nor how it handles these groups. "
         r"(iii)~\textit{Dataset level}: not reported in the paper; we add it because it is defined on every "
         r"item. "
         r"(iv)~\textit{Judges and decoding}: GPT-4 and Mistral are not re-run; our judges are different "
         r"models, asked for one integer score per item (no probability weighting of the scores), reasoning "
         r"effort low; GPT and Claude without temperature (not supported), DeepSeek and GLM with temperature "
         r"0 and seed 42 (one provider each: DeepInfra fp8 and Relace fp4). "
         r"(v)~\textit{Auto-CSEval}: we reuse the authors' calibrated evaluation steps (can\_120 for "
         r"relevance, can\_118 otherwise), optimised for GPT-4, instead of re-running the calibration for "
         r"each judge.}"),
        r"\label{tab:cseval-judges}", r"\end{table*}", "",
    ]
    return "\n".join(lines)


def segment_latex(items: int, hate_speeches: int) -> str:
    """Segment level without grouping (our dataset level): one correlation over all the items, the four
    dimensions side by side, Pearson r, Spearman rho and Kendall tau for each."""
    metrics = ("pearson", "spearman", "kendall")
    rows = {}
    for name, folder in OURS.items():
        results = json.loads((DATA / folder / "meta" / "correlations.json").read_text(encoding="utf-8"))
        if any(results[a]["dataset"]["n"] != items for a in ASPECTS):
            raise SystemExit(f"{name}: dataset-level correlations not over the whole subset")
        rows[name] = [results[a]["dataset"][m] for a in ASPECTS for m in metrics]
    best = [max(r[i] for r in rows.values()) for i in range(len(ASPECTS) * len(metrics))]

    def fmt(v, b):
        text = f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")
        return rf"\textbf{{{text}}}" if f"{v:.2f}" == f"{b:.2f}" else text

    spans = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ASPECTS)))
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{l" + "ccc" * len(ASPECTS) + "}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{NAMES[a]}}}}}" for a in ASPECTS) + r" \\",
        spans,
        r"\textbf{Judge} & " + " & ".join([r"$r$ & $\rho$ & $\tau$"] * len(ASPECTS)) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join([name, *(fmt(v, b) for v, b in zip(values, best))]) + r" \\" for name, values in rows.items()]
    lines += [
        r"\bottomrule", r"\end{tabular}",
        (r"\caption{Segment-level correlation, without grouping, of LLM judges with the CSEval expert ratings: "
         r"Pearson ($r$), Spearman ($\rho$) and Kendall ($\tau$-b) computed once over all the "
         rf"{items} scored counterspeeches (support $n={items}$ for every cell). Bold: best judge per column. "
         r"\textbf{Why the comparison with \citet{hengle-etal-2025-cseval} is not exact.} "
         r"(i)~The paper reports only sample-level correlations (one per hate speech, averaged) and a "
         r"system-level ranking, not this level, so its numbers are not directly comparable with these. "
         r"(ii)~The paper uses the whole CSEval test set; for cost we score one random subset of it (test set "
         r"= released rows not in the dev set: 7,426 items, 2,188 hate speeches): all the counterspeeches of "
         rf"{hate_speeches} hate speeches drawn at random (seed 42), the same for every judge. "
         r"(iii)~Our judges are different models from GPT-4 and Mistral, asked for one integer score per "
         r"item (no probability weighting of the scores), reasoning effort low; GPT and Claude without "
         r"temperature (not supported), DeepSeek and GLM with temperature 0 and seed 42 (one provider each: "
         r"DeepInfra fp8 and Relace fp4). "
         r"(iv)~Auto-CSEval reuses the authors' calibrated evaluation steps (can\_120 for relevance, "
         r"can\_118 otherwise), optimised for GPT-4, without re-running the calibration for each judge.}"),
        r"\label{tab:cseval-judges-segment}", r"\end{table*}", "",
    ]
    return "\n".join(lines)


def main() -> None:
    sample, dataset = ours("sample"), ours("dataset")
    items, hate_speeches = subset_size()
    (HERE / "cseval_correlations.tex").write_text(latex(sample, dataset, items, hate_speeches), encoding="utf-8")
    (HERE / "cseval_segment_level.tex").write_text(segment_latex(items, hate_speeches), encoding="utf-8")
    with (HERE / "cseval_correlations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "level", "judge", *[f"{a}_{m}" for a in ASPECTS for m in ("rho", "tau")],
                         "avg_rho", "avg_tau"])
        for name, values in PAPER.items():
            writer.writerow(["paper", "sample", name, *[f"{v:.3f}" for v in with_avg(values)]])
        for level, rows in (("sample", sample), ("dataset", dataset)):
            for name, values in rows.items():
                writer.writerow(["ours", level, name, *[f"{v:.3f}" for v in with_avg(values)]])
    print(f"Written cseval_correlations.tex, cseval_segment_level.tex and cseval_correlations.csv in {HERE}")


if __name__ == "__main__":
    main()
