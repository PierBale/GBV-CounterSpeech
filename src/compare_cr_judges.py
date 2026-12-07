"""Agreement between two context-relevance judges on the pairs both judged with the same prompt.

Reads data/context_relevance/judges/<model>/judgments_custom.jsonl of the two models (ratings 0-2,
one judge prompt) and reports, on the common pairs: Krippendorff's alpha (ordinal), Cohen's kappa
(unweighted, linear, quadratic), exact agreement, the confusion matrix, the mean rating per corpus
(paragraphs of the document base, paragraphs of the cards, arguments of the cards) and the share
of relevant pairs (rating >= 1). For reference, the self-consistency of each judge
(judgments_custom_repeat.jsonl: same pairs judged twice), where present.
Writes judges/<a>__vs__<b>.json next to the judgments.

Run from src (after `context_relevance.py judge --judge-model B --only-judged-by A`):
    python compare_cr_judges.py anthropic/claude-haiku-5.5 deepseek/deepseek-v4.1-flash-1017
"""

import argparse
import json
from pathlib import Path

import krippendorff
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

JUDGES = Path(__file__).resolve().parents[1] / "data" / "context_relevance" / "judges"
LABELS = [0, 1, 2]


def load(model: str, name: str = "judgments_custom.jsonl") -> pd.DataFrame:
    path = JUDGES / model.replace("/", "__") / name
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_json(path, lines=True)
    frame = frame[(frame["status"] == "ok") & frame["judge1"].notna()]
    return frame.drop_duplicates(["message_id", "passage_id"], keep="last")


def agreement(first: pd.Series, second: pd.Series) -> dict:
    a, b = first.astype(int).to_numpy(), second.astype(int).to_numpy()
    result = {"pairs": len(a),
              "alpha_ordinal": float(krippendorff.alpha(reliability_data=np.vstack([a, b]),
                                                        level_of_measurement="ordinal", value_domain=LABELS)),
              "exact_agreement": float((a == b).mean())}
    for weights in (None, "linear", "quadratic"):
        result[f"cohen_kappa_{weights or 'unweighted'}"] = float(cohen_kappa_score(a, b, labels=LABELS,
                                                                                    weights=weights))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("first", help="OpenRouter id of the first judge (e.g. anthropic/claude-haiku-5.5)")
    parser.add_argument("second", help="OpenRouter id of the second judge")
    args = parser.parse_args()

    first, second = load(args.first), load(args.second)
    common_prompts = set(first["prompt_sha256"]) & set(second["prompt_sha256"])
    if not common_prompts:
        raise SystemExit("The two judges share no prompt version.")
    keys = ["message_id", "passage_id", "prompt_sha256"]
    merged = first.merge(second[keys + ["judge1"]], on=keys, suffixes=("_a", "_b"))
    report = {"judges": [args.first, args.second], "prompt_sha256": sorted(p[:12] for p in common_prompts),
              "all": agreement(merged["judge1_a"], merged["judge1_b"]),
              "per_corpus": {c: agreement(g["judge1_a"], g["judge1_b"]) for c, g in merged.groupby("corpus")},
              "per_dataset": {d: agreement(g["judge1_a"], g["judge1_b"]) for d, g in merged.groupby("dataset")},
              "confusion_matrix": {"rows": args.first, "columns": args.second,
                                   "matrix": confusion_matrix(merged["judge1_a"], merged["judge1_b"],
                                                              labels=LABELS).tolist()}}
    by_corpus = merged.groupby("corpus")[["judge1_a", "judge1_b"]]
    report["mean_rating_per_corpus"] = {c: {args.first: float(row["judge1_a"]), args.second: float(row["judge1_b"])}
                                        for c, row in by_corpus.mean().iterrows()}
    report["relevant_share_per_corpus"] = {c: {args.first: float((g["judge1_a"] >= 1).mean()),
                                               args.second: float((g["judge1_b"] >= 1).mean())}
                                           for c, g in merged.groupby("corpus")}
    report["self_consistency"] = {}
    for model in (args.first, args.second):
        repeat = load(model, "judgments_custom_repeat.jsonl")
        if not repeat.empty:
            pair = load(model).merge(repeat[keys + ["judge1"]], on=keys, suffixes=("_a", "_b"))
            report["self_consistency"][model] = agreement(pair["judge1_a"], pair["judge1_b"])
    report["cost_usd"] = {args.first: float(first.loc[first.set_index(keys).index.isin(merged.set_index(keys).index),
                                                      "cost"].sum()),
                          args.second: float(second["cost"].sum())}

    out = JUDGES / f"{args.first.replace('/', '__')}__vs__{args.second.replace('/', '__')}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Written", out)


if __name__ == "__main__":
    main()
