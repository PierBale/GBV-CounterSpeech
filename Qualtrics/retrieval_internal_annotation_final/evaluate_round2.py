"""Second round of the common context-relevance survey: agreement and retrieval scores.

Input: results/comune_results_round2_num.csv, the Qualtrics export (choice codes) of
comune.qsf re-annotated in December by marem and marta (the third annotator did not take part).

- Agreement (pilot's `agreement_summary`: ordinal Krippendorff's alpha with item-bootstrap
  CI, exact agreement) for marem-marta in round 2, on all 29 items and on the 19 items not
  discussed after round 1 (the 10 discussed items are not independent: both annotators
  saw the harmonized score), compared with the same pair in round 1; test-retest of each
  annotator (round 1 vs round 2).
- Retrieval scores as in evaluate_retrieval.py (mean relevance@4, nDCG@4 with graded
  gains, mean over the 11 EDOS labels with bootstrap CI), with three gold labels for the
  29 common items (the 81 private items keep their single judgment):
    round1         the original gold (harmonized where discussed, else median of 3);
    round2_mean    mean of marem and marta in round 2 (0, 0.5, 1, 1.5, 2);
    round2_median3 median of marem and marta in round 2 and the third annotator in round 1;
    and without the outlier annotator (her 27 private items unjudged; condensed lists: unjudged chunks
    are dropped from the top-4, as in Sakai 2007, so a label's top-4 may be shorter):
    no_outlier_round1  common items: mean of marem and marta in round 1;
    no_outlier_round2  common items: mean of marem and marta in round 2.

Usage, from the repository root:
    python Qualtrics/retrieval_internal_annotation_final/evaluate_round2.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from evaluate_retrieval import (ANNOTATIONS, BOOTSTRAP, HERE, METRICS, agreement_summary, gold_labels,
                                label_scores, load_annotations, load_items, load_survey, runs_from_items,
                                summarize)

SEED = 20261204
ROUND2 = HERE / "results" / "comune_results_round2_num.csv"
PAIR = ("marem", "marta")
OUTLIER = "arianna"  # excluded in the no_outlier variants


def cohen_kappas(first, second) -> dict:
    return {f"cohen_kappa_{weights or 'unweighted'}": float(cohen_kappa_score(first, second, labels=[0, 1, 2],
                                                                              weights=weights))
            for weights in (None, "linear", "quadratic")}


def load_round2(path: Path) -> pd.DataFrame:
    """Annotators x items, with the annotator codes of the export mapped to names."""
    survey = json.loads((HERE / "comune.qsf").read_text(encoding="utf-8"))
    names = next({code: choice["Display"] for code, choice in e["Payload"]["Choices"].items()}
                 for e in survey["SurveyElements"]
                 if e["Element"] == "SQ" and e["Payload"]["DataExportTag"] == "Annotator")
    frame = load_survey(path, "comune")
    frame.index = [names[code] for code in frame.index]
    if frame.isna().any().any():
        raise ValueError(f"{path.name}: missing judgments")
    return frame


def evaluate_float(runs, gold: pd.DataFrame) -> pd.DataFrame:
    """evaluate_retrieval.evaluate, without casting the gold to int (round2_mean has halves);
    unjudged chunks (NaN gold) are left out of the qrels and of the rankings (condensed lists)."""
    qrels = {}
    for row in gold.itertuples():
        if not np.isnan(row.gold):
            qrels.setdefault(row.edos_label, {})[row.chunk_id] = float(row.gold)
    rows = []
    for pipeline, labels in runs.items():
        for label, ranking in labels.items():
            judged = [chunk for chunk in ranking if chunk in qrels[label]]
            rows.append({"configuration": pipeline, "label": label, "judged@4": len(judged),
                         **label_scores(judged, qrels[label])})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--round2", type=Path, default=ROUND2)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "evaluation_round2")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)

    items = load_items()
    common, private = load_annotations(ANNOTATIONS)
    round1, harmonized = common.loc[["marem", OUTLIER, "marta"]], common.loc["Harmonized"]
    round2 = load_round2(args.round2).loc[list(PAIR), round1.columns]
    discussed = harmonized.notna()

    def summary(frame, mask=None):
        frame = frame if mask is None else frame.loc[:, mask]
        result = agreement_summary(frame.T.to_numpy(dtype=float), rng, BOOTSTRAP)
        if len(frame) == 2:  # Cohen's kappa (sklearn): unweighted, linear and quadratic weights
            result.update(cohen_kappas(*frame.to_numpy(dtype=int)))
        return result

    agreement = {
        "round2_marem-marta": {"all_items": summary(round2), "not_discussed": summary(round2, ~discussed),
                               "discussed": summary(round2, discussed)},
        "round1_marem-marta": {"all_items": summary(round1.loc[list(PAIR)]),
                               "not_discussed": summary(round1.loc[list(PAIR)], ~discussed)},
        "round1_all_three": summary(round1),
        "test_retest": {name: {"all_items": summary(pd.concat([round1.loc[[name]], round2.loc[[name]]])),
                               "not_discussed": summary(pd.concat([round1.loc[[name]], round2.loc[[name]]]),
                                                        ~discussed)}
                        for name in PAIR},
        "round2_vs_harmonized_on_discussed": {
            name: float((round2.loc[name, discussed] == harmonized[discussed]).mean()) for name in PAIR},
        "score_distribution": {f"{r}_{name}": {str(v): int((frame.loc[name] == v).sum()) for v in (0, 1, 2)}
                               for r, frame in (("round1", round1), ("round2", round2)) for name in PAIR},
        "n_discussed_items": int(discussed.sum()),
    }

    base = gold_labels(common, private, items)
    golds = {"round1": base["gold"].astype(float)}
    golds["round2_mean"] = golds["round1"].copy()
    golds["round2_mean"][round2.columns] = round2.mean(axis=0)
    golds["round2_median3"] = golds["round1"].copy()
    golds["round2_median3"][round2.columns] = pd.concat([round2, round1.loc[[OUTLIER]]]).median(axis=0)

    outlier_items = base["survey"] == OUTLIER
    for name, frame in (("no_outlier_round1", round1), ("no_outlier_round2", round2)):
        golds[name] = golds["round1"].copy()
        golds[name][round2.columns] = frame.loc[list(PAIR)].mean(axis=0)
        golds[name][outlier_items] = np.nan

    runs = runs_from_items(items)
    summaries, per_label = [], []
    for name, gold in golds.items():
        scores = evaluate_float(runs, base.assign(gold=gold))
        per_label.append(scores.assign(gold=name))
        summaries.append(summarize(scores, np.random.default_rng(SEED))
                         .assign(gold=name, mean_judged_at4=scores.groupby("configuration")["judged@4"].mean()))
    summaries = pd.concat(summaries).reset_index().set_index(["gold", "configuration"])

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement_round2.json").write_text(json.dumps(agreement, indent=2) + "\n", encoding="utf-8")
    pd.concat([base[["survey", "edos_label", "chunk_id", "gold_source"]],
               pd.DataFrame(golds)], axis=1).to_csv(out / "gold_labels_round2.csv", index_label="question_id")
    pd.concat(per_label).to_csv(out / "scores_per_label_round2.csv", index=False)
    summaries.to_csv(out / "scores_summary_round2.csv")

    print(json.dumps(agreement, indent=2))
    pd.set_option("display.width", 200)
    print(summaries[METRICS + [f"{m}_ci_{s}" for m in METRICS for s in ("low", "high")] + ["mean_judged_at4"]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
