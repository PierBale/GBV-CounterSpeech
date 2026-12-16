"""Counter-speech experiment: zero-shot, RAG and card-RAG (hybrid RAG, half cards and half chunks, if
configured); the retrieval systems also with the EDOS label (predicted, and gold on EDOS) in the prompt and
as a retrieval filter. Settings in unito_amazon/counterspeech_experiment/config.py (default: counterspeech_v5).

Run from src:
  python counterspeech_experiment.py sample     # 300 unique messages per dataset (--sample-size all: EDOS test 970, MultiCONAN 560)
  python counterspeech_experiment.py generate   # retrieval + Gemma 4 E4B (GPU); v5: 5 systems per dataset
  python counterspeech_experiment.py judge      # JudgeLM, config.JUDGED_PAIRS, both orders (GPU)
  python counterspeech_experiment.py metrics    # MultiCONAN reference-based metrics (BERTScore: GPU)
  python counterspeech_experiment.py summary    # recompute judge_summary.json only
  python counterspeech_experiment.py quality    # RR, distinct-n, novelty, toxicity, factuality (GPU advised;
                                                # --generations PATH for another generations.jsonl)
  python counterspeech_experiment.py efficiency # latency, tokens, GPU memory per system, batch 1 (GPU;
                                                # --efficiency-per-dataset 25 messages per dataset)

The EDOS Task C labels must exist first, see run_counterspeech_experiment.sh.
"""

import argparse
import dataclasses
from pathlib import Path

from unito_amazon.counterspeech_experiment.config import ExperimentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["sample", "generate", "judge", "metrics", "summary", "efficiency", "quality"])
    parser.add_argument("--output-dir", type=Path, help="default: data/counterspeech_v5")
    parser.add_argument("--device", default=None)
    parser.add_argument("--generation-batch-size", type=int)
    parser.add_argument("--judge-batch-size", type=int)
    parser.add_argument("--sample-size", default=None,
                        help="messages per dataset, or 'all' (default: 300); a larger sample extends the saved one")
    parser.add_argument("--generations", type=Path,
                        help="quality: generations.jsonl to score (default: <output dir>/generations.jsonl)")
    parser.add_argument("--fsc", choices=["own", "shared", "both", "none"], default="both",
                        help="quality: Factuality Score premises (own evidence, shared source paragraphs, both, "
                             "or none: no NLI, the other metrics only)")
    parser.add_argument("--efficiency-per-dataset", type=int, default=25,
                        help="efficiency: messages per dataset (the first of the sample)")
    args = parser.parse_args()

    overrides = {"device": args.device}
    if args.sample_size:
        overrides["sample_size"] = None if args.sample_size == "all" else int(args.sample_size)
    if args.output_dir:
        overrides["output_dir"] = args.output_dir.resolve()
    if args.generation_batch_size:
        overrides["generation_batch_size"] = args.generation_batch_size
    if args.judge_batch_size:
        overrides["judge_batch_size"] = args.judge_batch_size
    config = dataclasses.replace(ExperimentConfig(), **overrides)

    if args.stage == "sample":
        from unito_amazon.counterspeech_experiment.data import load_or_create_subset

        load_or_create_subset(config)
    elif args.stage == "generate":
        from unito_amazon.counterspeech_experiment.generation import run_generation

        run_generation(config)
    elif args.stage == "judge":
        from unito_amazon.counterspeech_experiment.judging import run_judge

        run_judge(config)
    elif args.stage == "quality":
        from unito_amazon.counterspeech_experiment.quality import run_quality

        from counterspeech_experiment_tables import write_quality_table

        path = args.generations.resolve() if args.generations else config.generations_path
        fsc = {"both": ("own", "shared"), "none": ()}.get(args.fsc, (args.fsc,))
        run_quality(config, path, fsc)
        write_quality_table(path.parent / "quality_summary.json")  # quality.tex next to it
    elif args.stage == "efficiency":
        from unito_amazon.counterspeech_experiment.efficiency import run_efficiency

        run_efficiency(config, per_dataset=args.efficiency_per_dataset)
    elif args.stage == "metrics":
        from unito_amazon.counterspeech_experiment.metrics import run_metrics

        run_metrics(config)
    else:
        from unito_amazon.card_creation.io import write_json
        from unito_amazon.counterspeech_experiment.judging import summarize

        write_json(config.output_dir / "judge_summary.json", summarize(config))


if __name__ == "__main__":
    main()
