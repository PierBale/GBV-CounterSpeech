"""Context relevance of the retrieved evidence: does retrieval over the cards find more useful passages?

Settings (unito_amazon/context_relevance/config.py), each with 2 dense retrievers (Qwen3-Embedding-8B,
BGE-M3; exact cosine search, no reranking), top-10 passages per hateful message:
  chunks               paragraphs of the whole document base, query = hateful message
  card_chunks          only the paragraphs the cards were made from
  cards                the evidence of the cards
  chunks_label_query   whole document base, query = EDOS category + definition + message
  card_chunks_label    the paragraphs of the cards of the EDOS category
  cards_label          the cards of the EDOS category
EDOS category predicted by M7-FE (--gold adds on EDOS the gold one, *_gold). Messages: EDOS sexist dev/test
and Multi-Target CONAN WOMEN dev/test (our 20/80 split), 100 per dataset and split by default.

Retrieval keeps the top 10; the top 5 (--eval-k) are judged, once per pair with the custom prompt
(one judge, --judges 1), and evaluated for k = 1..5.

Judge: Claude Haiku 5.5 on OpenRouter (provider anthropic, reasoning effort low) unless --judge-model.

Run from src:
  python context_relevance.py retrieve                   # GPU (server): items, passages, rankings
  python context_relevance.py judge --dry-run            # pairs, requests, token estimate, a prompt
  python context_relevance.py judge [--limit 20]         # custom prompt, one judge (resumes)
  python context_relevance.py metrics                    # CR@k, P@k, nDCG@k, table, plots
  python context_relevance.py annotate [--per-setting 20]                       # human-validation workbook
  python context_relevance.py annotate-batches [--per-dataset 25 --batches 4]   # knowledge-base comparison:
                                   # chunks vs cards at the same rank, qwen3, 4 workbooks for 2+ annotators each
  python context_relevance.py judge --versions ragas --only-annotated           # original ragas prompt,
                                                                                # annotated pairs only
  python context_relevance.py judge --judge-model deepseek/deepseek-v4.1-flash-1017 --judge-provider deepinfra/fp8       --reasoning-effort low --only-judged-by anthropic/claude-haiku-5.5   # second judge, same pairs
  python context_relevance.py agreement --versions custom ragas --workbooks A.xlsx B.xlsx
  python context_relevance.py agreement-batches          # the annotated batches, as
                                   # human_eval/annotations/batch<N>_<annotator>.xlsx: agreement, human scores
                                   # paragraph vs card, judge vs humans (dev / test batches)
  python context_relevance.py agreement-batches --top-per-batch 3   # only the 3 annotators per batch most in
                                   # agreement with the others (sensitivity analysis)
Common options: --output-dir (default data/context_relevance), --messages-per-split N|all,
--splits dev test, --datasets edos multiconan, --retrievers qwen3 bge_m3, --k-max 10, --eval-k 5. EDOS dev labels: EDOS Classifier/
run_official_task_c.sh with EDOS_SPLIT=dev DATASETS=edos (run_context_relevance stage "classifier").
The judge needs OPENROUTER_API (project .env or environment) and ragas; judging resumes.
"""

import argparse
import dataclasses
from pathlib import Path

from unito_amazon.context_relevance.config import (DEFAULT_VERSIONS, JUDGE_VERSIONS, RETRIEVERS, SETTINGS,
                                                   RelevanceConfig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["retrieve", "judge", "metrics", "annotate", "annotate-batches", "agreement",
                                          "agreement-batches"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--datasets", nargs="+", choices=["edos", "multiconan"])
    parser.add_argument("--splits", nargs="+", choices=["dev", "test"])
    parser.add_argument("--messages-per-split", help="messages per dataset and split, or 'all' (default 100); "
                        "judge/metrics/annotate: the first N of the retrieved ones")
    parser.add_argument("--k-max", type=int, help="retrieve: passages kept per ranking (default 10)")
    parser.add_argument("--eval-k", type=int, help="judge/metrics/annotate: passages judged per ranking (default 5)")
    parser.add_argument("--judges", type=int, choices=[1, 2], help="judge prompts per pair (default 1)")
    parser.add_argument("--repeat", action="store_true",
                        help="judge: judge again the pairs already judged with these prompts (self-consistency)")
    parser.add_argument("--only-previous", action="store_true",
                        help="judge: only the pairs already judged with other prompts (e.g. a pilot, after a prompt change)")
    parser.add_argument("--only-annotated", action="store_true",
                        help="judge: only the pairs of the annotation workbook (e.g. --versions ragas)")
    parser.add_argument("--only-judged-by", metavar="MODEL",
                        help="judge: only the pairs this other judge model judged with the same prompts "
                             "(e.g. anthropic/claude-haiku-5.5, to compare two judges)")
    parser.add_argument("--settings", nargs="+", choices=list(SETTINGS),
                        help="judge/metrics/annotate: only these settings (default: all six)")
    parser.add_argument("--gold", action="store_true", help="EDOS: also the label settings with the gold label")
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, help="default: qwen3 bge_m3")
    parser.add_argument("--judge-model", help="OpenRouter model id of the judge (default anthropic/claude-haiku-5.5)")
    parser.add_argument("--judge-provider", help="one OpenRouter provider for every request (no fallback)")
    parser.add_argument("--workers", type=int, help="parallel judge requests (default 8)")
    parser.add_argument("--judge-temperature", help="float, or 'none' not to send it (default 0; none for Claude)")
    parser.add_argument("--judge-seed", help="int, or 'none' not to send it (default 42; none for Claude)")
    parser.add_argument("--reasoning-effort", help="OpenRouter reasoning effort of the judge, e.g. low")
    parser.add_argument("--versions", nargs="+", choices=JUDGE_VERSIONS, default=list(DEFAULT_VERSIONS),
                        help="custom (default) and/or ragas (the original prompts)")
    parser.add_argument("--limit", type=int, help="judge: only N pending pairs drawn at random, seed 42 (a quick test)")
    parser.add_argument("--dry-run", action="store_true", help="judge: count pairs and show a prompt, no API calls")
    parser.add_argument("--per-setting", type=int, default=20, help="annotate: pairs per dataset and setting")
    parser.add_argument("--per-dataset", type=int, default=25,
                        help="annotate-batches: messages per dataset (each with a paragraph and a card)")
    parser.add_argument("--batches", type=int, default=4, help="annotate-batches: workbooks")
    parser.add_argument("--workbooks", nargs="+", type=Path, help="agreement: annotated workbooks")
    parser.add_argument("--annotations-dir", type=Path,
                        help="agreement-batches: folder of batch<N>/<annotator>.xlsx (default human_eval/annotations)")
    parser.add_argument("--top-per-batch", type=int,
                        help="agreement-batches: only the N annotators of each batch most in agreement with the others")
    args = parser.parse_args()

    config = RelevanceConfig()
    overrides = {}
    if args.output_dir:
        overrides["output_dir"] = args.output_dir.resolve()
    if args.device:
        overrides["experiment"] = dataclasses.replace(config.experiment, device=args.device)
    if args.datasets:
        overrides["datasets"] = tuple(args.datasets)
    if args.splits:
        overrides["splits"] = tuple(args.splits)
    if args.messages_per_split:
        overrides["messages_per_split"] = None if args.messages_per_split == "all" else int(args.messages_per_split)
    if args.k_max:
        overrides["k_max"] = args.k_max
    if args.eval_k:
        overrides["eval_k"] = args.eval_k
    if args.judges:
        overrides["judges"] = args.judges
    if args.gold:
        overrides["gold"] = True
    if args.settings:
        overrides["settings"] = tuple(args.settings)
    if args.retrievers:
        overrides["retrievers"] = tuple(args.retrievers)
    elif args.stage == "annotate-batches":
        overrides["retrievers"] = ("qwen3",)  # the retriever of the counter-speech ablation
    if args.judge_model:
        overrides["judge_model"] = args.judge_model
    if args.judge_provider:
        overrides["judge_provider"] = args.judge_provider
    if args.workers:
        overrides["judge_workers"] = args.workers
    # Default judge: Claude Haiku 5.5 (no temperature / seed, which Claude models on OpenRouter refuse).
    # Another model gets temperature 0 and seed 42 unless the options say otherwise.
    other = args.judge_model is not None and not args.judge_model.startswith("anthropic/")
    for option, field, cast, default in (("judge_temperature", "judge_temperature", float, 0.0),
                                         ("judge_seed", "judge_seed", int, 42)):
        value = getattr(args, option)
        if value is not None:
            overrides[field] = None if value.lower() == "none" else cast(value)
        elif other:
            overrides[field] = default
    if other and not args.judge_provider:
        overrides["judge_provider"] = None  # the default provider (anthropic) serves only Claude
    if args.reasoning_effort:
        overrides["judge_reasoning_effort"] = args.reasoning_effort
    config = dataclasses.replace(config, **overrides)

    if args.stage == "retrieve":
        from unito_amazon.context_relevance.retrieval import run_retrieval

        run_retrieval(config)
    elif args.stage == "judge":
        from unito_amazon.context_relevance.judge import run_judge

        run_judge(config, tuple(args.versions), args.limit, args.dry_run, args.only_annotated, args.only_previous,
                  args.repeat, args.only_judged_by)
    elif args.stage == "metrics":
        from unito_amazon.context_relevance.metrics import run_metrics

        run_metrics(config, tuple(args.versions))
    elif args.stage == "annotate":
        from unito_amazon.context_relevance.annotation import write_annotation_workbook

        write_annotation_workbook(config, args.per_setting)
    elif args.stage == "annotate-batches":
        from unito_amazon.context_relevance.annotation import write_annotation_batches

        write_annotation_batches(config, args.per_dataset, args.batches)
    elif args.stage == "agreement-batches":
        from unito_amazon.context_relevance.annotation import run_batch_agreement

        run_batch_agreement(config, args.annotations_dir.resolve() if args.annotations_dir else None,
                            tuple(args.versions), args.top_per_batch)
    else:
        from unito_amazon.context_relevance.annotation import run_agreement

        if not args.workbooks:
            parser.error("agreement needs --workbooks")
        run_agreement(config, [path.resolve() for path in args.workbooks], tuple(args.versions))


if __name__ == "__main__":
    main()
