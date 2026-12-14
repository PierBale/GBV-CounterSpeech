"""Robustness of the CSEval judge comparison (same 400 CSEval test items for every judge).

The sample-level correlation of make_table.py averages, per aspect, the Spearman correlation over the
hate speeches with at least two responses, non-constant human scores and non-constant judge scores; the
last condition depends on the judge, so every judge is averaged over a different set of hate speeches.
This script reports, per judge and aspect (relevance, coherence, suitableness):
  sample           as make_table.py (hate speeches where the judge is constant left out)
  sample_common    only the hate speeches usable for every judge (same set for all)
  sample_zero      a hate speech where the judge is constant counts as 0 (no discrimination)
  dataset          one Spearman correlation over all items
and, for each judge against the reference judge (--reference), the difference of the mean over the
three aspects with a 95% cluster bootstrap interval (hate speeches resampled, 2,000 resamples, seed 0),
for sample_zero and dataset (both defined on every resample).
Writes robustness.json and robustness.md next to this script.
Run: python data/cseval_comparison/robustness.py [--reference "GPT-6 Luna (Auto-CSEval)"]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from make_table import OURS

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
ASPECTS = ("relevance", "coherence", "suitableness")


def load(folder: str) -> dict:
    """(aspect, hate speech) -> list of (uuid, judge score, human score)."""
    groups = defaultdict(list)
    for line in (DATA / folder / "meta" / "predictions.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row["aspect"] in ASPECTS and row["score"] is not None:
            groups[row["aspect"], row["hs_id"]].append((row["uuid"], row["score"], row["gold"]))
    return groups


def eligible(rows: list) -> bool:
    """At least two responses with non-constant human scores (judge-independent)."""
    return len(rows) > 1 and len({gold for _, _, gold in rows}) > 1


def rho(rows: list) -> float | None:
    """Spearman over the responses of one hate speech; None if the judge is constant."""
    if len({score for _, score, _ in rows}) < 2:
        return None
    return float(spearmanr([s for _, s, _ in rows], [g for _, _, g in rows]).statistic)


def scores(judges: dict, hs_by_aspect: dict, common: dict) -> dict:
    result = {}
    for name, groups in judges.items():
        entry = {}
        for aspect in ASPECTS:
            hs = hs_by_aspect[aspect]
            values = {h: rho(groups[aspect, h]) for h in hs}
            defined = [v for v in values.values() if v is not None]
            rows = [r for h in hs_by_aspect["all_" + aspect] for r in groups[aspect, h]]
            entry[aspect] = {
                "sample": float(np.mean(defined)), "sample_hs": len(defined),
                "sample_common": float(np.mean([values[h] for h in common[aspect]])), "common_hs": len(common[aspect]),
                "sample_zero": float(np.mean([0.0 if v is None else v for v in values.values()])), "zero_hs": len(values),
                "dataset": float(spearmanr([s for _, s, _ in rows], [g for _, _, g in rows]).statistic)}
        result[name] = entry
    return result


def per_hs_zero(groups: dict) -> dict:
    """(aspect, hate speech) -> per-hate-speech Spearman, 0 where the judge is constant; only eligible ones."""
    return {(a, h): (lambda v: 0.0 if v is None else v)(rho(rows)) for (a, h), rows in groups.items() if eligible(rows)}


def mean_over_aspects(groups: dict, zero: dict, clusters: list, level: str) -> float:
    """Mean over the aspects of sample_zero (over `clusters`, with repetitions) or dataset Spearman."""
    values = []
    for aspect in ASPECTS:
        if level == "sample_zero":
            values.append(np.mean([zero[aspect, h] for h in clusters if (aspect, h) in zero]))
        else:
            rows = [r for h in clusters for r in groups[aspect, h]]
            values.append(spearmanr([s for _, s, _ in rows], [g for _, _, g in rows]).statistic)
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", default="GPT-6 Luna (Auto-CSEval)")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    judges = {name: load(folder) for name, folder in OURS.items()}
    sizes = {name: len({u for rows in g.values() for u, _, _ in rows}) for name, g in judges.items()}
    if len(set(sizes.values())) != 1:
        raise SystemExit(f"The judges are not on the same items: {sizes}")
    any_judge = next(iter(judges.values()))
    hs_by_aspect = {}
    for aspect in ASPECTS:
        hs_all = sorted(h for a, h in any_judge if a == aspect)
        hs_by_aspect["all_" + aspect] = hs_all
        hs_by_aspect[aspect] = [h for h in hs_all if eligible(any_judge[aspect, h])]
    common = {aspect: [h for h in hs_by_aspect[aspect] if all(rho(g[aspect, h]) is not None for g in judges.values())]
              for aspect in ASPECTS}
    table = scores(judges, hs_by_aspect, common)

    clusters = sorted({h for _, h in any_judge})
    rng = np.random.default_rng(0)
    draws = [list(rng.choice(clusters, len(clusters))) for _ in range(args.resamples)]
    zeros = {name: per_hs_zero(groups) for name, groups in judges.items()}
    reference = {level: [mean_over_aspects(judges[args.reference], zeros[args.reference], d, level) for d in [clusters, *draws]]
                 for level in ("sample_zero", "dataset")}
    differences = {}
    for name, groups in judges.items():
        if name == args.reference:
            continue
        differences[name] = {}
        for level in ("sample_zero", "dataset"):
            values = [mean_over_aspects(groups, zeros[name], d, level) for d in [clusters, *draws]]
            diffs = np.array(values) - np.array(reference[level])
            low, high = np.nanpercentile(diffs[1:], [2.5, 97.5])
            differences[name][level] = {"difference": float(diffs[0]), "ci95": [float(low), float(high)]}

    out = {"items": next(iter(sizes.values())), "hate_speeches": len(clusters), "reference": args.reference,
           "scores": table, "differences_from_reference": differences}
    (HERE / "robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [f"# CSEval judges: robustness ({out['items']} items, {len(clusters)} hate speeches)", "",
             "Mean over relevance, coherence, suitableness (Spearman).", "",
             "| Judge | Sample | Sample, common HS | Sample, constant = 0 | Dataset |", "|---|---|---|---|---|"]
    for name, entry in table.items():
        cells = [np.mean([entry[a][k] for a in ASPECTS]) for k in ("sample", "sample_common", "sample_zero", "dataset")]
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in cells) + " |")
    lines += ["", f"Hate speeches per aspect: common to all judges "
              + ", ".join(f"{a} {len(common[a])}" for a in ASPECTS) + "; eligible (constant = 0) "
              + ", ".join(f"{a} {len(hs_by_aspect[a])}" for a in ASPECTS) + ".", "",
              f"## Difference from {args.reference} (cluster bootstrap, 95% CI)", "",
              "| Judge | Sample, constant = 0 | Dataset |", "|---|---|---|"]
    for name, d in differences.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{d[level]['difference']:+.3f} [{d[level]['ci95'][0]:+.3f}, {d[level]['ci95'][1]:+.3f}]"
            for level in ("sample_zero", "dataset")) + " |")
    (HERE / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
