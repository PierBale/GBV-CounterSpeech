"""Paper tables and per-label figures of the human evaluation, with marem and marta only.

Reads the outputs of
  retrieval_internal_annotation_final/evaluate_round2.py   (gold "no_outlier_round2": common
      items = mean of marem and marta in the second round; the outlier annotator's private items unjudged,
      condensed top-4 lists) and
  model_annotation_pilot/evaluate_cards_no_outlier.py      (gold "harmonized": common cards =
      harmonized score where discussed, else mean of marem and marta; the outlier annotator's private cards out),
and writes to Qualtrics/paper_no_outlier/: tables.tex (the four tables of the paper) and
figs/human_context_relevance_per_label.pdf, figs/human_generation_per_label.pdf.
In the paper the two annotators are A1 (marem) and A2 (marta).

Usage, from the repository root (after the two scripts above):
    python Qualtrics/paper_no_outlier.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RETRIEVAL = HERE / "retrieval_internal_annotation_final"
CARDS = HERE / "model_annotation_pilot"
sys.path[:0] = [str(RETRIEVAL), str(CARDS)]
import evaluate_cards  # noqa: E402
import latex_table  # noqa: E402
import plot_results  # noqa: E402

OUT = HERE / "paper_no_outlier"
RETRIEVAL_GOLD, CARDS_GOLD = "no_outlier_round2", "harmonized"


def number(value: float) -> str:
    return f"{value:.2f}".replace("-", "$-$")


KAPPA = r"$\kappa_w$: Cohen's kappa with quadratic weights; "


def cells(stats: dict) -> str:
    """alpha & quadratic-weighted kappa & exact agreement."""
    return " & ".join(number(stats[key]) for key in ("alpha_ordinal", "cohen_kappa_quadratic",
                                                      "pairwise_exact_agreement"))


def retrieval_tables() -> str:
    agreement = json.loads((RETRIEVAL / "results" / "evaluation_round2" / "agreement_round2.json").read_text())
    first, second = agreement["round1_marem-marta"]["all_items"], agreement["round2_marem-marta"]["all_items"]
    agreement_tex = "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Inter-annotator agreement on context relevance, on the 29 items annotated by both annotators "
        r"(A1, A2). $\alpha$: ordinal Krippendorff's alpha; " + KAPPA + r"Exact: exact match, the share of items "
        r"with the same score. After the discussion, both annotators annotated the 29 items again. $\uparrow$: "
        r"higher is better.}",
        r"\label{tab:context-relevance-agreement}",
        r"\begin{tabular}{lccc}", r"\toprule",
        r"\textbf{Annotators} & \textbf{$\alpha$} $\uparrow$ & \textbf{$\kappa_w$} $\uparrow$ & \textbf{Exact} $\uparrow$ \\",
        r"\midrule", r"\multicolumn{4}{l}{\textit{Before discussion}} \\",
        rf"A1--A2 & {cells(first)} \\",
        r"\midrule", r"\multicolumn{4}{l}{\textit{After discussion}} \\",
        rf"A1--A2 & {cells(second)} \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    per_label = pd.read_csv(RETRIEVAL / "results" / "evaluation_round2" / "scores_per_label_round2.csv")
    per_label = per_label[per_label["gold"] == RETRIEVAL_GOLD]
    table = per_label.groupby("configuration")[[m for m, _ in latex_table.METRICS]].agg(["mean", "std", "count"])
    scores_tex = latex_table.latex(table.sort_values((latex_table.METRICS[0][0], "mean"), ascending=False))
    old = r"the label, in the best order). $\uparrow$"
    assert old in scores_tex
    scores_tex = scores_tex.replace(old, (
        r"the label, in the best order). Only the paragraphs judged by A1 or A2 count (on average 3.1 of the "
        r"top-4); mean $\pm$ standard deviation over the 11 EDOS labels. $\uparrow$"))

    figures = OUT / "figs"
    plot_results.FIGURES = figures
    plot_results.figure_heatmap(per_label, [("mean_relevance@4", "Context Relevance", 2.0)],
                                "human_context_relevance_per_label")
    return agreement_tex + "\n" + scores_tex


def cards_tables() -> str:
    agreement = json.loads((CARDS / "results" / "evaluation_no_outlier" / "agreement_no_outlier.json").read_text())
    row = " & ".join(cells(agreement[d]["before_discussion"]) for d in evaluate_cards.DIMENSIONS)
    header = " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{n}}}}}" for n in evaluate_cards.DIMENSIONS.values())
    agreement_tex = "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Inter-annotator agreement on the cards, on the 45 cards annotated by both annotators (A1, A2), "
        r"before discussion. $\alpha$: ordinal Krippendorff's alpha; " + KAPPA + r"Exact: exact match, the share "
        r"of cards with the same score. $\uparrow$: higher is better.}",
        r"\label{tab:cards-agreement}",
        r"\begin{tabular}{lcccccc}", r"\toprule",
        f" & {header} \\\\", r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"\textbf{Annotators}"
        + r" & \textbf{$\alpha$} $\uparrow$ & \textbf{$\kappa_w$} $\uparrow$ & \textbf{Exact} $\uparrow$" * 2 + r" \\",
        r"\midrule", f"A1--A2 & {row} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    summary = pd.read_csv(CARDS / "results" / "evaluation_no_outlier" / "scores_summary.csv")
    summary = summary[summary["gold"] == CARDS_GOLD].set_index("generator_model")
    scores_tex = evaluate_cards.scores_latex(summary)
    old = r"Both range from 0 (not relevant) to 2 (relevant)."
    assert old in scores_tex
    scores_tex = scores_tex.replace(old, old + (
        rf" Cards judged by A1 or A2 ({int(summary['cards'].sum())} of 132); mean $\pm$ standard deviation "
        r"over the 11 EDOS labels."))

    per_label = pd.read_csv(CARDS / "results" / "evaluation_no_outlier" / "scores_per_label.csv")
    evaluate_cards.figure_per_label(per_label[per_label["gold"] == CARDS_GOLD],
                                    OUT / "figs" / "human_generation_per_label")
    return agreement_tex + "\n" + scores_tex


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tex = "% Paragraph Retrieval\n\n" + retrieval_tables() + "\n% Argument Generation\n\n" + cards_tables()
    (OUT / "tables.tex").write_text(tex, encoding="utf-8")
    print(tex)
    print("Figures in", OUT / "figs")


if __name__ == "__main__":
    main()
