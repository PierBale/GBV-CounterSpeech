"""Card annotation (faithfulness, answer relevance) with marem and marta only.

Same data and functions as evaluate_cards.py, without the outlier annotator (A2 in the three-annotator tables):
- Agreement marem-marta on the 45 common cards (pilot's `agreement_summary`), before the
  discussion and after it (the discussed cards take the harmonized score).
- Gold labels: on the common cards, the mean of marem and marta (0, 0.5, 1, 1.5, 2;
  variant "harmonized": the harmonized score where the card was discussed); on the private
  cards, the annotator's judgment; the outlier annotator's 29 private cards are left out (103 cards).
- Per generator model: mean over the 11 EDOS labels of the per-label mean (and std), and the
  paired Wilcoxon signed-rank test (scipy) on the (label, reranker rank) pairs where both
  models' cards are still judged.

Usage, from the repository root:
    python Qualtrics/model_annotation_pilot/evaluate_cards_no_outlier.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score

from evaluate_cards import (ANNOTATIONS, BOOTSTRAP, DIMENSIONS, MODELS, OUTPUT, SEED, agreement_summary,
                            load_items, load_survey)

PAIR = ["marem", "marta"]


def cohen_kappas(first, second) -> dict:
    """Cohen's kappa (sklearn): unweighted, linear and quadratic weights."""
    return {f"cohen_kappa_{weights or 'unweighted'}": float(cohen_kappa_score(first, second, labels=[0, 1, 2],
                                                                              weights=weights))
            for weights in (None, "linear", "quadratic")}


def scores(gold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    per_label = gold.groupby(["generator_model", "primary_edos_label"])[list(DIMENSIONS)].mean()
    summary = per_label.groupby("generator_model").agg(["mean", "std"])
    summary.columns = [f"{dimension}_{stat}" for dimension, stat in summary.columns]
    summary["cards"] = gold.groupby("generator_model").size()
    gpt, deepseek = MODELS
    tests = {}
    for dimension in DIMENSIONS:
        paired = gold.pivot_table(index=["primary_edos_label", "reranker_rank"], columns="generator_model",
                                  values=dimension).dropna()
        difference = paired[gpt] - paired[deepseek]
        test = wilcoxon(paired[gpt], paired[deepseek], zero_method="wilcox")
        tests[dimension] = {"pairs": int(len(paired)), "mean_difference_gpt_minus_deepseek": float(difference.mean()),
                            "gpt_better": int((difference > 0).sum()), "deepseek_better": int((difference < 0).sum()),
                            "ties": int((difference == 0).sum()), "statistic": float(test.statistic),
                            "p": float(test.pvalue)}
    return per_label.reset_index().rename(columns={"primary_edos_label": "label"}), summary, tests


def main():
    rng = np.random.default_rng(SEED)
    items = load_items()
    common = load_survey(ANNOTATIONS / "best-model-harmonized.csv", "comune")
    private = {name: load_survey(next(ANNOTATIONS.glob(f"best-model-{name}_*.csv")), name) for name in PAIR}

    agreement, golds = {}, {}
    for dimension in DIMENSIONS:
        judges, harmonized = common[dimension].loc[PAIR], common[dimension].loc["Harmonized"]
        discussed = harmonized.notna()
        after = judges.copy()
        after.loc[:, discussed] = np.tile(harmonized[discussed].to_numpy(), (len(PAIR), 1))
        agreement[dimension] = {
            "before_discussion": {**agreement_summary(judges.T.to_numpy(dtype=float), rng, BOOTSTRAP),
                                  **cohen_kappas(*judges.to_numpy(dtype=int))},
            "after_discussion": {**agreement_summary(after.T.to_numpy(dtype=float), rng, BOOTSTRAP),
                                 **cohen_kappas(*after.to_numpy(dtype=int))},
            "n_discussed_items": int(discussed.sum()),
            "score_distribution": {name: {str(v): int((judges.loc[name] == v).sum()) for v in (0, 1, 2)}
                                   for name in PAIR},
        }
        mean = judges.mean(axis=0)
        privates = [private[name][dimension].iloc[0] for name in PAIR]
        golds.setdefault("mean", {})[dimension] = pd.concat([mean, *privates])
        golds.setdefault("harmonized", {})[dimension] = pd.concat([harmonized.where(discussed, mean), *privates])

    results = {}
    for variant, values in golds.items():
        gold = items.loc[values["faithfulness"].index, ["generator_model", "primary_edos_label", "reranker_rank"]]
        gold = gold.assign(**values)
        if gold[list(DIMENSIONS)].isna().any().any():
            raise ValueError("Missing judgments.")
        per_label, summary, tests = scores(gold)
        results[variant] = {"per_label": per_label, "summary": summary, "tests": tests}

    out = OUTPUT.parent / "evaluation_no_outlier"
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement_no_outlier.json").write_text(json.dumps(agreement, indent=2) + "\n", encoding="utf-8")
    pd.concat({v: r["summary"] for v, r in results.items()}, names=["gold"]).to_csv(out / "scores_summary.csv")
    pd.concat([r["per_label"].assign(gold=v) for v, r in results.items()]).to_csv(out / "scores_per_label.csv",
                                                                                   index=False)
    (out / "paired_wilcoxon.json").write_text(json.dumps({v: r["tests"] for v, r in results.items()}, indent=2) + "\n",
                                              encoding="utf-8")

    for dimension, values in agreement.items():
        print(dimension, "discussed", values["n_discussed_items"],
              {stage: {k: round(values[stage][k], 3) for k in ("alpha_ordinal", "alpha_ci_low", "alpha_ci_high",
                                                                "pairwise_exact_agreement")}
               for stage in ("before_discussion", "after_discussion")})
    for variant, result in results.items():
        print(f"\n== gold: {variant}")
        print(result["summary"].round(3).to_string())
        print(json.dumps(result["tests"], indent=2))


if __name__ == "__main__":
    main()
