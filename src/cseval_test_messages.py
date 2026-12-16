"""The test messages of the counterspeech evaluation, disjoint from the dev messages.

Dev = the messages of the ablation table (the message_ids of the judge's summary.json for one generator:
100 per dataset, used to choose the configuration). Test = the other messages of the ablation generations,
whatever their split in generations.csv (for MTCo, the old dev/test division does not count):
  EDOS  --edos messages drawn at random (seeded) from the non-dev ones (default 460)
  MTCo  every non-dev message (460)
The message ids are the same for every generator (checked against all the generations.csv found).

Writes data/counterspeech_ablation/test_messages_<n EDOS>.json, the input of
  python cseval_luna.py ablation ... --message-ids ../data/counterspeech_ablation/test_messages_460.json
Run from src:  python cseval_test_messages.py
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ABLATION = ROOT / "data" / "counterspeech_ablation"
DEV = ROOT / "data" / "cseval_glm-5.3-flash_relace_auto" / "ablation" / "qwen3-235b-a22b-2507" / "summary.json"
SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", type=Path, default=DEV, help="summary.json whose message_ids are the dev messages")
    parser.add_argument("--edos", type=int, default=460, help="EDOS test messages to draw (MTCo: all)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    dev = {source: set(map(str, ids)) for source, ids in
           json.loads(args.dev.read_text(encoding="utf-8"))["message_ids"].items()}
    messages = {}
    for path in sorted(ABLATION.glob("*/generations.csv")):
        frame = pd.read_csv(path, usecols=["source", "id"], keep_default_na=False, dtype=str)
        ids = {source: set(part.id) for source, part in frame.groupby("source")}
        if messages and ids != messages:
            raise SystemExit(f"{path} has other messages than the other generators")
        messages = ids

    chosen = {}
    for source, ids in sorted(messages.items()):
        pool = sorted(ids - dev[source])
        if source == "edos":
            if args.edos > len(pool):
                raise SystemExit(f"Only {len(pool)} non-dev EDOS messages")
            pool = sorted(random.Random(f"{args.seed}|{source}|test").sample(pool, args.edos))
        chosen[source] = pool
        assert not set(pool) & dev[source]
        print(f"{source}: {len(ids)} messages, {len(dev[source])} dev, {len(pool)} test")

    out = ABLATION / f"test_messages_{args.edos}.json"
    out.write_text(json.dumps({
        "description": "Test messages: disjoint from the dev messages (the ablation table's); EDOS drawn at random "
                       "among the non-dev ones, MTCo all the non-dev ones.",
        "dev_from": str(args.dev.relative_to(ROOT)), "seed": args.seed,
        "counts": {s: len(i) for s, i in chosen.items()}, "message_ids": chosen}, indent=1), encoding="utf-8")
    print(f"Written {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
