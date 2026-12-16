"""JudgeLM pairwise evaluation of the competitors' counterspeech against Ours (k4_argument_edosR) of each generator.

Same hateful messages and counterspeech as the CSEval comparison (competitors_cseval.ipynb): the competitor
counterspeech of cseval_glm-5.3-flash_relace_auto/generations.csv (ids <our id>#n, every one judged), each
against Ours of each generator on the same hateful message, in both presentation orders. Judge, prompt,
parsing and retries are those of the counter-speech experiment (unito_amazon.counterspeech_experiment.judging):
JudgeLM-7B with the "social_media" criteria by default, the prompt of Damo et al. (2025, arXiv:2510.12316,
Appendix B) for the comparison with other counter-speech systems.

Run (GPU; JudgeLM-7B in fp16 needs about 14 GB), from any directory:
  python cs_competitors/competitors_judgelm.py judge [--device cuda] [--batch-size 16] [--criteria facts]
Resumable: judgments are appended to <output dir>/judgments.jsonl and the judged comparisons are skipped.
The tables are made by competitors_judgelm.ipynb.
"""

import argparse
import gc
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unito_amazon.card_creation.io import append_jsonl, read_jsonl  # noqa: E402
from unito_amazon.counterspeech_experiment.judging import comparison_key  # noqa: E402
from unito_amazon.evaluation.schema import JUDGE_PROTOCOL_VERSION  # noqa: E402

COMPETITORS = ROOT / "cs_competitors"
COMPETITOR_GENERATIONS = COMPETITORS / "cseval_glm-5.3-flash_relace_auto" / "generations.csv"
OUR_GENERATIONS = ROOT / "data" / "counterspeech_ablation"
GENERATORS = ("qwen3-235b-a22b-2507", "gemma-4-26b-a4b", "qwen3.5-9b")
OURS = "k4_argument_edosR"
JUDGE_MODEL = "BAAI/JudgeLM-7B-v1.0"
MAX_RETRIES, RETRY_TEMPERATURE = 5, 0.7  # as ExperimentConfig


def output_dir(criteria: str) -> Path:
    return COMPETITORS / f"judgelm-7b_{criteria}"


def ours_name(generator: str) -> str:
    return f"ours:{generator}"


def build_comparisons() -> list[dict]:
    """Every competitor counterspeech against Ours of every generator, both orders (A = Ours)."""
    competitors = pd.read_csv(COMPETITOR_GENERATIONS, dtype={"id": str}, keep_default_na=False)
    competitors["message_id"] = competitors.id.str.split("#").str[0]
    comparisons = []
    for generator in GENERATORS:
        ours = pd.read_csv(OUR_GENERATIONS / generator / "generations.csv", dtype={"id": str}, keep_default_na=False,
                           usecols=["id", "source", "system", "generated_counter_speech"])
        ours = ours[(ours.source == "multiconan") & (ours.system == OURS)].set_index("id").generated_counter_speech
        missing = set(competitors.message_id) - set(ours.index)
        if missing:
            raise ValueError(f"{generator}: no {OURS} counterspeech for {sorted(missing)[:5]} ...")
        for row in competitors.itertuples():
            texts = {ours_name(generator): ours[row.message_id].strip(), row.system: row.generated_counter_speech}
            pair = (ours_name(generator), row.system)
            for order, (first, second) in (("a_first", pair), ("b_first", pair[::-1])):
                comparisons.append({
                    "id": row.id, "message_id": row.message_id, "split": row.split, "source": "multiconan",
                    "generator": generator, "competitor": row.system, "system_a": pair[0], "system_b": pair[1],
                    "order": order, "hateful_message": row.hateful_message,
                    "response_1_strategy": first, "response_1": texts[first],
                    "response_2_strategy": second, "response_2": texts[second],
                })
    return comparisons


def load_judgments(path: Path) -> list[dict]:
    """The valid judgments (judgments.jsonl) of the current comparisons (the latest one if judged twice)."""
    current = {comparison_key(record) for record in build_comparisons()}
    latest = {}
    for record in read_jsonl(path) if path.exists() else []:
        if record["judgment"].get("winner") is not None and comparison_key(record) in current:
            latest[comparison_key(record)] = record
    return list(latest.values())


def run_judge(criteria: str, device: str | None, batch_size: int) -> None:
    out = output_dir(criteria)
    out.mkdir(exist_ok=True)
    path = out / "judgments.jsonl"
    comparisons = build_comparisons()
    done = {comparison_key(record) for record in load_judgments(path)}
    pending = [record for record in comparisons if comparison_key(record) not in done]
    print(f"{len(comparisons)} comparisons, {len(comparisons) - len(pending)} already judged -> {path}")
    if not pending:
        return
    from unito_amazon.evaluation.judge import LLMJudge
    from unito_amazon.evaluation.prompts import CounterSpeechPairwisePrompt
    from unito_amazon.llm.factory import LLMFactory

    llm = LLMFactory.create({"provider": "huggingface", "model_name": JUDGE_MODEL, "device": device, "dtype": None})
    judge = LLMJudge(llm=llm, prompt=CounterSpeechPairwisePrompt(criteria), max_retries=MAX_RETRIES,
                     retry_temperature=RETRY_TEMPERATURE)
    try:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            for record, result in zip(batch, judge.judge_batch(batch), strict=True):
                append_jsonl(path, {**record, "judge_model": JUDGE_MODEL, "judge_protocol": JUDGE_PROTOCOL_VERSION,
                                    "judge_criteria": criteria, "judgment": result.model_dump(),
                                    "judged_at": datetime.now(timezone.utc).isoformat()})
            print(f"Judged {min(start + len(batch), len(pending))}/{len(pending)}")
    finally:
        llm.destroy()
        gc.collect()
    unparsed = len(comparisons) - len(load_judgments(path))
    print(f"Done; {unparsed} comparisons without a valid judgment (rerun to retry them).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["judge", "count"], help="count: comparisons and judged ones, no GPU")
    parser.add_argument("--criteria", default="social_media", choices=["social_media", "facts"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.stage == "judge":
        run_judge(args.criteria, args.device, args.batch_size)
    else:
        comparisons = build_comparisons()
        path = output_dir(args.criteria) / "judgments.jsonl"
        print(f"{len(comparisons)} comparisons, {len(load_judgments(path))} judged ({path})")
        print(pd.DataFrame(comparisons).groupby(["competitor", "split"]).size().unstack())


if __name__ == "__main__":
    main()
