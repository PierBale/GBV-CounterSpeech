"""A subset of the counterspeech ablation generations (some systems, some messages), to run the quality
metrics (NLI Factuality Score, toxicity, RR, distinct-n, ...) only where they are needed:

  python ablation_subset.py --generator qwen3-235b-a22b-2507 --message-ids ../data/counterspeech_ablation/test_messages_460.json
  python counterspeech_experiment.py quality --generations ../data/counterspeech_ablation/qwen3-235b-a22b-2507/subsets/main_test_messages_460/generations.csv

The messages: --message-ids (a JSON with "message_ids": {source: [ids]}, e.g. from cseval_test_messages.py)
or --dev (the message_ids of the judge's summary.json: the ablation table's dev messages). The systems:
--systems, default those of the main table of cseval_ablation_table.py (zero-shot, RAG, ours and its
ablations, k = --k). Writes data/counterspeech_ablation/<generator>/subsets/main_<name>/ with the rows of
generations.csv and a manifest.json whose passages path is relative to the project (read_generations
resolves it), so the quality stage runs on any machine with the repository.
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ABLATION = ROOT / "data" / "counterspeech_ablation"
DEV = ROOT / "data" / "cseval_glm-5.3-flash_relace_auto" / "ablation" / "{generator}" / "summary.json"
PASSAGES = "data/context_relevance_ablation/passages.jsonl"
MAIN_SYSTEMS = ("k0", "k{k}_paragraph", "k{k}_argument_edosR", "k{k}_argument", "k{k}_paragraph_edosR")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", default="qwen3-235b-a22b-2507")
    messages = parser.add_mutually_exclusive_group(required=True)
    messages.add_argument("--message-ids", type=Path, help="JSON with 'message_ids': {source: [ids]}")
    messages.add_argument("--dev", action="store_true", help="the dev messages (the judge's ablation summary.json)")
    parser.add_argument("--systems", nargs="+", help="default: the systems of the main table")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    if args.dev:
        source_file, name = Path(str(DEV).format(generator=args.generator)), "dev"
    else:
        source_file, name = args.message_ids, args.message_ids.stem
    wanted = {source: set(map(str, ids)) for source, ids in
              json.loads(source_file.read_text(encoding="utf-8"))["message_ids"].items()}
    systems = args.systems or [s.format(k=args.k) for s in MAIN_SYSTEMS]

    folder = ABLATION / args.generator
    with (folder / "generations.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [r for r in reader if r["system"] in systems and r["id"] in wanted.get(r["source"], ())]
    found = {(r["source"], r["id"]) for r in rows}
    expected = {(s, i) for s, ids in wanted.items() for i in ids}
    if found != expected or {r["system"] for r in rows} != set(systems):
        raise SystemExit(f"Missing: {len(expected - found)} messages, systems {set(systems) - {r['system'] for r in rows}}")
    assert len(rows) == len(expected) * len(systems)

    out = folder / "subsets" / f"main_{name}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "generations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["rankings"] = {**manifest.get("rankings", {}), "passages.jsonl": PASSAGES}
    manifest["subset"] = {"of": str((folder / "generations.csv").relative_to(ROOT)), "messages_from": str(source_file),
                          "systems": systems, "rows": len(rows),
                          "messages": {s: len(ids) for s, ids in wanted.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {len(rows)} rows ({len(systems)} systems x {len(expected)} messages)")


if __name__ == "__main__":
    main()
