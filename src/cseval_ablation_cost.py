"""Cost estimate of scoring the counterspeech ablation with a CSEval judge (default: GLM-5.3 Flash,
Auto-CSEval, provider Relace) on the chosen aspects (default: relevance, coherence, suitableness).

Calibration on the judge's own CSEval run (its cache.sqlite, first attempts only):
  - prompt tokens = a + b * prompt characters (numpy.polyfit), so the longer ablation messages and
    counterspeeches are priced with the judge's tokenizer, not with a characters-per-token guess;
  - completion tokens (reasoning included): mean per aspect;
  - price per prompt and completion token: least squares (numpy.linalg.lstsq) of the cost OpenRouter
    returned for each call on its prompt and completion tokens.
The prompts of the ablation are built with cseval.prompts.scoring_messages and the judge's steps
(auto_steps.json), exactly as cseval.judges.PromptJudge builds them. Retries are not counted.

Writes cseval_cost_estimate.json and .md in --output-dir.
Run (from src, with the Python that has the cseval package):
  py cseval_ablation_cost.py
"""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from cseval.aspects import Aspect
from cseval.data import Item
from cseval.prompts import scoring_messages

ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIR = ROOT / "data" / "cseval_glm-5.3-flash_relace_auto"
GENERATORS = ("qwen3.5-9b", "qwen3-235b-a22b-2507", "gemma-4-26b-a4b")
SUBSETS = {"all": None, "test only": "test"}
MESSAGES_PER_DATASET = (50, 100, 200, 300)


def calibration(cache: Path, steps: dict, aspects: list[Aspect]) -> dict:
    rows = []
    with sqlite3.connect(cache) as db:
        for body, usage in db.execute("select body, usage from calls"):
            body, usage = json.loads(body), json.loads(usage)
            if len(body["messages"]) != 2 or usage.get("cost") is None:
                continue  # retries
            system = body["messages"][0]["content"]
            aspect = next((a for a in Aspect if steps[a.value].strip() in system), None)
            rows.append({"aspect": aspect, "chars": sum(len(m["content"]) for m in body["messages"]),
                         "prompt": usage["prompt_tokens"], "completion": usage["completion_tokens"],
                         "cost": usage["cost"]})
    frame = pd.DataFrame(rows)
    slope, intercept = np.polyfit(frame.chars, frame.prompt, 1)
    residual = frame.prompt - (intercept + slope * frame.chars)
    (price_in, price_out), *_ = np.linalg.lstsq(frame[["prompt", "completion"]].to_numpy(float),
                                                frame.cost.to_numpy(float), rcond=None)
    return {"calls": len(frame), "tokens_intercept": float(intercept), "tokens_per_char": float(slope),
            "token_fit_max_abs_error": float(residual.abs().max()),
            "completion_tokens": {a.value: float(frame[frame.aspect == a].completion.mean()) for a in aspects},
            "price_prompt_per_mtok": float(price_in * 1e6), "price_completion_per_mtok": float(price_out * 1e6),
            "observed_cost_per_call": float(frame.cost.mean()),
            "observed_prompt_tokens_per_call": float(frame.prompt.mean())}


def per_message_costs(path: Path, steps: dict, aspects: list[Aspect], cal: dict) -> pd.DataFrame:
    """One row per (message, system): predicted cost and prompt tokens over the chosen aspects."""
    frame = pd.read_csv(path, usecols=["id", "source", "split", "system", "hateful_message",
                                       "generated_counter_speech"])
    costs, tokens = [], []
    for hs, cs in zip(frame.hateful_message.fillna(""), frame.generated_counter_speech.fillna("")):
        item = Item(uuid="", hs_id="", hatespeech=hs.strip(), counterspeech=cs.strip(), reference="",
                    cs_type="", annotator="", gold={}, in_dev=False)
        cost = prompt_total = 0.0
        for aspect in aspects:
            chars = sum(len(text) for _, text in scoring_messages(aspect, item, steps[aspect.value]))
            prompt = cal["tokens_intercept"] + cal["tokens_per_char"] * chars
            cost += (prompt * cal["price_prompt_per_mtok"]
                     + cal["completion_tokens"][aspect.value] * cal["price_completion_per_mtok"]) / 1e6
            prompt_total += prompt
        costs.append(cost)
        tokens.append(prompt_total)
    return frame.assign(cost=costs, prompt_tokens=tokens).drop(columns=["hateful_message",
                                                                        "generated_counter_speech"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge-dir", type=Path, default=JUDGE_DIR)
    parser.add_argument("--ablation-dir", type=Path, default=ROOT / "data" / "counterspeech_ablation")
    parser.add_argument("--generators", nargs="+", default=list(GENERATORS))
    parser.add_argument("--aspects", nargs="+", default=["relevance", "coherence", "suitableness"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "counterspeech_ablation")
    args = parser.parse_args()

    aspects = [Aspect(a) for a in args.aspects]
    steps = json.loads((args.judge_dir / "auto_steps.json").read_text(encoding="utf-8"))
    judge, steps = steps["llm"], steps["steps"]
    cal = calibration(args.judge_dir / "cache.sqlite", steps, aspects)

    result = {"judge": judge, "judge_dir": str(args.judge_dir), "aspects": args.aspects, "calibration": cal,
              "generators": {}}
    for generator in args.generators:
        frame = per_message_costs(args.ablation_dir / generator / "generations.csv", steps, aspects, cal)
        entry = {"systems": int(frame.system.nunique())}
        for name, split in SUBSETS.items():
            part = frame if split is None else frame[frame.split == split]
            per_message = part.groupby(["source", "id"]).cost.sum()  # all the systems of one message
            by_source = per_message.groupby(level="source")
            entry[name] = {
                "messages": {s: int(n) for s, n in by_source.size().items()},
                "counterspeeches": len(part), "calls": len(part) * len(aspects),
                "prompt_tokens_per_call": float(part.prompt_tokens.mean() / len(aspects)),
                "cost_usd": float(part.cost.sum()),
                "cost_per_message_usd": {s: float(c) for s, c in by_source.mean().items()},
            }
        result["generators"][generator] = entry
        print(f"{generator}: {entry['all']['cost_usd']:.2f} USD (all), {entry['test only']['cost_usd']:.2f} (test only)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cseval_cost_estimate.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (args.output_dir / "cseval_cost_estimate.md").write_text(markdown(result), encoding="utf-8")
    print(f"Written {args.output_dir / 'cseval_cost_estimate.md'}")


def markdown(result: dict) -> str:
    cal, gens = result["calibration"], result["generators"]
    systems = next(iter(gens.values()))["systems"]
    k = len(result["aspects"])
    lines = [
        "# Stima dei costi CSEval sulle ablation", "",
        f"- giudice: {result['judge']} (Auto-CSEval), aspetti: {', '.join(result['aspects'])}",
        f"- calibrazione su {cal['calls']} chiamate reali del giudice su CSEval: "
        f"{cal['observed_prompt_tokens_per_call']:.0f} token di prompt e "
        f"{cal['observed_cost_per_call']:.2e} USD in media a chiamata",
        f"- prezzo stimato: {cal['price_prompt_per_mtok']:.3f} USD/M token di prompt, "
        f"{cal['price_completion_per_mtok']:.3f} USD/M token di completamento; "
        f"token di prompt = {cal['tokens_intercept']:.0f} + {cal['tokens_per_char']:.3f} x caratteri "
        f"(errore massimo {cal['token_fit_max_abs_error']:.0f} token)", "",
        "## Ablation completa", "",
        f"{systems} sistemi per messaggio, {k} chiamate per counterspeech.", "",
        "| Generatore | Sottoinsieme | Messaggi (EDOS / MTCo) | Counterspeech | Chiamate | Token prompt/chiamata | Costo (USD) |",
        "|---|---|---|---|---|---|---|",
    ]
    for generator, entry in gens.items():
        for subset in SUBSETS:
            e = entry[subset]
            lines.append(f"| {generator} | {subset} | {e['messages'].get('edos', 0)} / "
                         f"{e['messages'].get('multiconan', 0)} | {e['counterspeeches']:,} | {e['calls']:,} | "
                         f"{e['prompt_tokens_per_call']:.0f} | {e['cost_usd']:.2f} |")
    for subset in SUBSETS:
        total = sum(e[subset]["cost_usd"] for e in gens.values())
        lines.append(f"| **tutti** | {subset} | | | {sum(e[subset]['calls'] for e in gens.values()):,} | | "
                     f"**{total:.2f}** |")
    lines += ["", "## Campione di N messaggi per dataset (test, tutti i sistemi)", "",
              "| N per dataset | " + " | ".join(gens) + " | Tutti |", "|---|" + "---|" * (len(gens) + 1)]
    for n in MESSAGES_PER_DATASET:
        cells = [n * sum(e["test only"]["cost_per_message_usd"].values()) for e in gens.values()]
        lines.append(f"| {n} | " + " | ".join(f"{c:.2f}" for c in cells) + f" | {sum(cells):.2f} |")
    lines += ["", "Note: stima senza retry (nella validazione su CSEval nessuna risposta illeggibile); "
              "il costo per N messaggi usa il costo medio per messaggio di ciascun dataset (test).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
