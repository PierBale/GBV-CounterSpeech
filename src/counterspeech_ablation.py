"""Counter-speech ablation: k (0-5) x evidence (paragraph / argument) x EDOS in retrieval x EDOS in
generation, 42 systems per message; by default every EDOS test message (970) and every Multi-Target
CONAN WOMEN message (dev + test, 560): 64,260 generations per generator (unito_amazon/counterspeech_experiment/ablation.py,
docs/ablation_counterspeech.md). Generators in ablation.GENERATORS: Qwen/Qwen3-235B-A22B-Instruct-2507
(enabled) and Qwen/Qwen3.5-9B (disabled, already generated: set "enabled": True there to use it again).

The evidence comes from the context-relevance rankings, so first (GPU, Qwen3-Embedding-8B and BGE-M3):
  python context_relevance.py retrieve --output-dir ../data/context_relevance_ablation --splits dev test --messages-per-split all

Run from src:
  python counterspeech_ablation.py plan                       # systems, requests, example prompts (no GPU)
  python counterspeech_ablation.py generate --limit 42        # quick test on the GPU
  python counterspeech_ablation.py generate                   # everything (resumes)
  python counterspeech_ablation.py generate --generators qwen3-235b-a22b-2507
  python counterspeech_ablation.py reparse   # parse again the responses that were not valid JSON
Options: --rankings-dir, --output-dir (default data/counterspeech_ablation/<generator>/generations.csv),
--messages-per-dataset N|all (default all), --k 0 1 2 3 4 5, --evidence paragraph argument [card_paragraph],
--datasets edos multiconan, --retriever qwen3, --batch-size, --device.
Then the local metrics (toxicity, FSC, intrinsic), as for the other runs:
  python counterspeech_experiment.py quality --generations ../data/counterspeech_ablation/qwen3.5-9b/generations.csv
"""

import argparse
import dataclasses
from collections import Counter
from pathlib import Path

from unito_amazon.counterspeech_experiment.ablation import EVIDENCE, GENERATORS, AblationConfig, plan_requests, systems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["plan", "generate", "reparse"])
    parser.add_argument("--generators", nargs="+", choices=list(GENERATORS),
                        help="default: the enabled ones")
    parser.add_argument("--rankings-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--messages-per-dataset", help="N or 'all' (default: all)")
    parser.add_argument("--k", nargs="+", type=int)
    parser.add_argument("--evidence", nargs="+", choices=list(EVIDENCE))
    parser.add_argument("--datasets", nargs="+", choices=["edos", "multiconan"])
    parser.add_argument("--retriever", choices=["qwen3", "bge_m3"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, help="generate: only the first N pending requests per generator")
    parser.add_argument("--device")
    args = parser.parse_args()

    overrides = {}
    for option, field_name in (("rankings_dir", "rankings_dir"), ("output_dir", "output_dir")):
        if getattr(args, option):
            overrides[field_name] = getattr(args, option).resolve()
    if args.messages_per_dataset:
        overrides["messages_per_dataset"] = None if args.messages_per_dataset == "all" else int(args.messages_per_dataset)
    for option, field_name in (("k", "k_values"), ("evidence", "evidence"), ("datasets", "datasets")):
        if getattr(args, option):
            overrides[field_name] = tuple(getattr(args, option))
    if args.retriever:
        overrides["retriever"] = args.retriever
    if args.device:
        overrides["device"] = args.device
    config = dataclasses.replace(AblationConfig(), **overrides)

    if args.stage == "reparse":  # the not-valid JSON responses, with the current parser
        from unito_amazon.counterspeech_experiment.ablation import reparse_generations

        for generator in args.generators or [name for name, spec in GENERATORS.items() if spec["enabled"]]:
            reparse_generations(config.generations_path(generator))
        return
    if args.stage == "plan":
        planned = systems(config)
        requests = plan_requests(config)
        print(f"{len(planned)} systems per dataset: " + ", ".join(s["system"] for s in planned))
        print("Requests per dataset:", dict(Counter(r["item"]["source"] for r in requests)))
        print(f"Total: {len(requests)} generations per generator")
        print("Generators:", {name: ("enabled" if spec["enabled"] else "disabled") + f" ({spec['model']})"
                              for name, spec in GENERATORS.items()})
        lengths = sorted(len(r["system_prompt"]) + len(r["prompt"]) for r in requests)
        print(f"Prompt length (characters, system + user): median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
        first = requests[0]["item"]["id"]
        for name in ("k0", "k0_edosG", "k3_paragraph_edosR", "k2_argument_edosR_edosG"):
            example = next((r for r in requests if r["item"]["id"] == first and r["system"] == name), None)
            if example:
                print(f"\n===== {name} ({first}) =====\n--- system ---\n{example['system_prompt']}\n"
                      f"--- user ---\n{example['prompt']}")
        return

    from unito_amazon.counterspeech_experiment.ablation import run_generation

    generators = args.generators or [name for name, spec in GENERATORS.items() if spec["enabled"]]
    for generator in generators:
        run_generation(config, generator, limit=args.limit, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
