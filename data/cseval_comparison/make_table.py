"""Table: CSEval judges of this project vs the best results of the CSEval paper (Hengle et al., NAACL 2025).

Reads data/cseval_*/meta/correlations.json (same 202 CSEval test items, 50 hate speeches, seed 42)
and writes cseval_correlations.tex and cseval_correlations.csv next to this script.
Paper values: Table 1 of https://aclanthology.org/2025.naacl-long.279 (sample-level Spearman rho and
Kendall tau, CSEval test set, averaged over 39 trials).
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
}


def ours(level: str) -> dict:
    rows = {}
    for name, folder in OURS.items():
        results = json.loads((DATA / folder / "meta" / "correlations.json").read_text(encoding="utf-8"))
        rows[name] = {a: (results[a][level]["spearman"], results[a][level]["kendall"]) for a in ASPECTS}
        rows[name]["groups"] = {a: results[a][level].get("groups") for a in ASPECTS}
    return rows


def with_avg(values: dict) -> list[float]:
    cells = [v for a in ASPECTS for v in values[a]]
    return cells + [sum(values[a][0] for a in ASPECTS) / 4, sum(values[a][1] for a in ASPECTS) / 4]


def latex(sample: dict, dataset: dict) -> str:
    """One block of rows per dimension (and one for the average); columns: sample and dataset level."""
    def fmt(v, best=None):
        text = f"{v:.3f}".replace("-", "$-$")
        return rf"\textbf{{{text}}}" if best is not None and abs(v - best) < 5e-4 else text

    def values(rows, dimension):
        if dimension == "AVG":
            return {name: tuple(sum(r[a][i] for a in ASPECTS) / len(ASPECTS) for i in (0, 1))
                    for name, r in rows.items()}
        return {name: r[dimension] for name, r in rows.items()}

    lines = [
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{Sample level}} & \multicolumn{2}{c}{\textbf{Dataset level}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"\textbf{Judge} & $\rho$ & $\tau$ & $\rho$ & $\tau$ \\",
    ]
    for dimension in (*ASPECTS, "AVG"):
        paper, ours_sample, ours_dataset = (values(PAPER, dimension), values(sample, dimension),
                                            values(dataset, dimension))
        best = [max(v[i] for v in table.values()) for table in (ours_sample, ours_dataset) for i in (0, 1)]
        title = NAMES.get(dimension, "Average over the four dimensions")
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\"]
        lines += [rf"{name}$^\dagger$ & {fmt(rho)} & {fmt(tau)} & -- & -- \\" for name, (rho, tau) in paper.items()]
        lines.append(r"\cmidrule(lr){1-5}")
        for name in ours_sample:
            cells = (*ours_sample[name], *ours_dataset[name])
            lines.append(f"{name} & " + " & ".join(fmt(v, b) for v, b in zip(cells, best)) + r" \\")
    groups = sorted({g for r in sample.values() for g in r["groups"].values() if g})
    lines += [
        r"\bottomrule", r"\end{tabular}",
        (r"\caption{Correlation of LLM judges with the CSEval expert ratings, per dimension: Spearman ($\rho$) "
         r"and Kendall ($\tau$). $^\dagger$: best results reported by \citet{hengle-etal-2025-cseval} (Table 1, "
         r"whole test set, 39 trials; sample level only). Other rows: our judges on a 202-item subset of the "
         r"test set (50 hate speeches, seed 42). Sample level: correlation over the responses to each hate "
         r"speech, averaged over hate speeches; hate speeches whose judge or human scores are constant are "
         f"skipped, leaving {groups[0]}--{groups[-1]}"
         r" of 50 per cell. Dataset level: one correlation over the 202 items. Auto-CSEval steps: the authors' "
         r"calibrated candidates (can\_120 for relevance, can\_118 otherwise); one integer score per item, "
         r"reasoning effort low; GPT and Claude without temperature (not supported), DeepSeek with temperature "
         r"0 and seed 0 (provider DeepInfra, fp8). Bold: best of our judges in each dimension.}"),
        r"\label{tab:cseval-judges}", r"\end{table}", "",
    ]
    return "\n".join(lines)


def main() -> None:
    sample, dataset = ours("sample"), ours("dataset")
    (HERE / "cseval_correlations.tex").write_text(latex(sample, dataset), encoding="utf-8")
    with (HERE / "cseval_correlations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "level", "judge", *[f"{a}_{m}" for a in ASPECTS for m in ("rho", "tau")],
                         "avg_rho", "avg_tau"])
        for name, values in PAPER.items():
            writer.writerow(["paper", "sample", name, *[f"{v:.3f}" for v in with_avg(values)]])
        for level, rows in (("sample", sample), ("dataset", dataset)):
            for name, values in rows.items():
                writer.writerow(["ours", level, name, *[f"{v:.3f}" for v in with_avg(values)]])
    print(f"Written {HERE / 'cseval_correlations.tex'} and .csv")


if __name__ == "__main__":
    main()
