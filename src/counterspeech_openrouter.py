"""Counter-speech generation with a model served by OpenRouter (default Qwen3-235B-A22B-2507), run
locally; separate from the server run (Gemma 4 E4B, counterspeech_experiment.py). Run from src, with
the API key OPENROUTER_API in the project .env or in the environment:

  python counterspeech_openrouter.py --dry-run   # plan, show one prompt, no API calls
  python counterspeech_openrouter.py             # generate (rerunning skips what is done)
  options: --output-dir ../data/counterspeech_v5  --per-dataset 50  --model qwen/qwen3-235b-a22b-2507
           --strategies rag rag_label_query card_rag card_rag_label  --evidence-from PATH  --workers 8
           --limit N (only the first N pending requests, printed in full: a quick test)
           --provider parasail (one OpenRouter provider for every request, no fallback; "any": routing)
  python counterspeech_openrouter.py --per-dataset 25 --strategies rag_label_query_gen card_rag_label_gen

Systems + EDOS in generation (LABEL_IN_PROMPT, only here): the evidence of rag_label_query /
card_rag_label (the EDOS label steers retrieval) and the prompt with the EDOS category of the message
(name and definition, "GBV:" line), for the comparison of RAG vs Card-RAG when both also state it.

Messages: --per-dataset messages drawn at random (seed of the experiment, 42) from the whole pool of
each dataset (EDOS: sexist test messages, 970; Multi-Target CONAN: target WOMEN, 560). With the same
seed they are the first messages of the experiment subset, so the server run covers them too.
Prompts: those of the experiment (config.prompt_style and label_in_prompt, the same as Gemma; in v5
the EDOS label only steers retrieval, the prompt of a + EDOS system is that of the system without it).
Evidence: retrieval needs Qwen3-Embedding-8B on a GPU, so the evidence (and the EDOS category) of
each message and system is read from the generations of a server run (--evidence-from, default
<output dir>/generations.jsonl). Retrieval does not depend on the prompts: another version with the
same retrieval settings gives the same evidence (../data/counterspeech_v4/generations.jsonl: same
messages, k = 4, indexes and queries). When that file has the same prompts, every prompt is checked
to be identical to the one sent to Gemma.
Requests: temperature 0 (Gemma decodes greedily), max_tokens = config.max_new_tokens, seed 42, all
served by the same provider (--provider, which must support these parameters); inputs refused by the provider's moderation
(HTTP 403) are recorded with status "moderated" and no counter-speech.
Writes to <output dir>/openrouter/<model, '/' -> '__'>__<provider>/:
  generations.jsonl  one record per message and system: the fields of generations.jsonl plus
                     status, provider, finish reason, usage (tokens, cost in USD) and request
  manifest.json      settings, messages, evidence source (sha256), git state, key usage, totals
"""

import argparse
import json
import dataclasses
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

from unito_amazon.card_creation.io import file_sha256, read_jsonl, write_json
from unito_amazon.card_creation.openrouter_generation import (
    BASE_URL, TRANSIENT_STATUSES, git_state, headers, key_usage, load_api_key, print_key_usage,
)
from unito_amazon.counterspeech_experiment.config import PROJECT_ROOT, ExperimentConfig
from unito_amazon.counterspeech_experiment.data import build_subset
from unito_amazon.counterspeech_experiment.generation import build_prompts
from unito_amazon.generation.schema import parse_counter_narrative
from unito_amazon.retrieval.schema import Document, RetrievalResult

DEFAULT_MODEL = "qwen/qwen3-235b-a22b-2507"
DEFAULT_STRATEGIES = ("rag", "rag_label_query", "card_rag", "card_rag_label")
# Every request to the same provider: providers may serve the model with different quantizations or
# inference stacks, so mixing them would add a difference between the systems compared.
DEFAULT_PROVIDER = "parasail"
# Copied from the record of the evidence source (same message).
ITEM_FIELDS = ("id", "source", "split", "target", "edos_label", "predicted_edos_label", "classifier",
               "hateful_message", "reference_counter_speech", "edos_label_used", "edos_label_used_kind",
               "evidence")
# System -> system whose evidence it uses, with the EDOS category also stated in the prompt.
LABEL_IN_PROMPT = {"rag_label_query_gen": "rag_label_query", "card_rag_label_gen": "card_rag_label"}
ATTEMPTS = 8


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


# The data folder is synced by OneDrive, which briefly locks a file after it is written: replacing
# it (io.append_jsonl / write_json write a temporary file and rename it) can fail with "Access
# denied". Records are appended in place instead, and the manifest is retried.
def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_json(path: Path, value: dict, attempts: int = 10) -> None:
    for attempt in range(attempts):
        try:
            write_json(path, value)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(1)


def plan(config: ExperimentConfig, per_dataset: int, strategies, evidence_path: Path) -> tuple[list, list]:
    """The sampled messages, and one job (evidence record, system prompt, prompt) per message and system."""
    sample = build_subset(dataclasses.replace(config, sample_size=per_dataset))["items"]
    evidence_of = {strategy: LABEL_IN_PROMPT.get(strategy, strategy) for strategy in strategies}
    wanted = {(item["id"], evidence_of[strategy]) for item in sample for strategy in strategies}
    sources = {}
    for record in read_jsonl(evidence_path):
        key = (record["id"], record["generation_strategy"])
        if key in wanted:
            sources[key] = record
    missing = sorted(wanted - set(sources))
    if missing:
        raise SystemExit(f"{len(missing)} message/system pairs have no evidence in {evidence_path} "
                         f"(e.g. {missing[0]}): run the generate stage on the server first, or pass "
                         f"--evidence-from with the generations of a run with the same retrieval settings.")
    prompts = build_prompts(config)
    label_prompts = build_prompts(dataclasses.replace(config, label_in_prompt=True))
    jobs, same_prompts = [], 0
    for item in sample:
        for strategy in strategies:
            base = evidence_of[strategy]
            source = sources[(item["id"], base)]
            prompt = label_prompts[base] if strategy in LABEL_IN_PROMPT else prompts[strategy]
            if strategy in LABEL_IN_PROMPT and not prompt.uses_category:
                raise ValueError(f"{strategy}: prompt style {config.prompt_style} has no category variant.")
            if source["hateful_message"] != item["hateful_message"]:
                raise ValueError(f"{item['id']}: the hateful message differs in {evidence_path}.")
            results = [RetrievalResult(document=Document(id=e["id"], text=e["text"], metadata=e["metadata"]),
                                       score=e["score"], rank=e["rank"], retriever_name="recorded")
                       for e in source["evidence"]]
            args, category = [results], None
            if prompt.uses_category:
                if not source["category_in_prompt"]:
                    raise ValueError(f"{item['id']}, {strategy}: no EDOS category in {evidence_path}.")
                category = list(source["category_in_prompt"])
                args.append(tuple(category))
            text = prompt.build(item["hateful_message"], *args)
            if source["system_prompt"] == prompt.system_prompt:
                if source["prompt"] != text:
                    raise ValueError(f"{item['id']}, {strategy}: prompt differs from the one in {evidence_path}.")
                same_prompts += 1
            jobs.append({"source": source, "strategy": strategy, "evidence_strategy": base,
                         "category": category, "system_prompt": prompt.system_prompt, "prompt": text})
    print(f"Prompts identical to those of {evidence_path.name}: {same_prompts}/{len(jobs)} "
          f"(0 when that run used other prompts).")
    return sample, jobs


def request_body(model: str, provider: str | None, job: dict, config: ExperimentConfig) -> dict:
    routing = {"require_parameters": True}
    if provider:
        routing.update({"order": [provider], "allow_fallbacks": False})
    return {"model": model,
            "messages": [{"role": "system", "content": job["system_prompt"]},
                         {"role": "user", "content": job["prompt"]}],
            "temperature": 0, "max_tokens": config.max_new_tokens, "seed": config.sample_seed,
            "provider": routing, "usage": {"include": True}}


def complete(api_key: str, body: dict) -> tuple[str, dict, float | None]:
    """("ok", response) or ("moderated", error), with the wall-clock seconds of the answered request
    (client side, network included; failed attempts excluded); retries rate limits and provider failures."""
    last = None
    for attempt in range(ATTEMPTS):
        try:
            start = time.perf_counter()
            response = requests.post(f"{BASE_URL}/chat/completions", json=body, headers=headers(api_key),
                                     timeout=180)
            seconds = time.perf_counter() - start
        except requests.RequestException as error:
            last = repr(error)
        else:
            if response.status_code == 403:  # input flagged by the provider's moderation
                return "moderated", {"error": response.text[:2000]}, seconds
            if response.status_code == 200:
                data = response.json()
                if data.get("choices"):
                    return "ok", data, seconds
                last = f"200 without choices: {str(data)[:300]}"  # error reported inside the body
            elif response.status_code in TRANSIENT_STATUSES:
                last = f"HTTP {response.status_code}: {response.text[:300]}"
            else:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"No answer after {ATTEMPTS} attempts (last: {last}).")


def generate(api_key: str, model: str, provider: str | None, job: dict, config: ExperimentConfig) -> dict:
    body = request_body(model, provider, job, config)
    status, data, seconds = complete(api_key, body)
    choice = data["choices"][0] if status == "ok" else {}
    raw = (choice.get("message") or {}).get("content") if status == "ok" else None
    text, valid = parse_counter_narrative(raw) if raw else ("", False)
    source = job["source"]
    return {**{field: source[field] for field in ITEM_FIELDS},
            "category_in_prompt": job["category"], "evidence_strategy": job["evidence_strategy"],
            "generation_strategy": job["strategy"], "generation_model": model,
            "generated_counter_speech": text, "response_format_valid": valid, "raw_response": raw,
            "system_prompt": job["system_prompt"], "prompt": job["prompt"],
            "status": status, "error": data.get("error") if status != "ok" else None,
            "provider": data.get("provider"), "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"), "latency_seconds": seconds, "openrouter_id": data.get("id"),
            "request": {key: value for key, value in body.items() if key != "messages"},
            "generated_at": now()}


def totals(path: Path) -> dict:
    records = read_jsonl(path) if path.exists() else []
    cost = sum((record.get("usage") or {}).get("cost") or 0 for record in records)
    return {"records": len(records), "status": dict(Counter(record["status"] for record in records)),
            "invalid_json": sum(record["status"] == "ok" and not record["response_format_valid"] for record in records),
            "finish_reason": dict(Counter(str(record["finish_reason"]) for record in records)),
            "providers": dict(Counter(str(record["provider"]) for record in records)),
            "cost_usd": round(cost, 6)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, help="experiment folder (default: data/counterspeech_v5)")
    parser.add_argument("--per-dataset", type=int, default=50)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", default=DEFAULT_PROVIDER,
                        help=f"OpenRouter provider slug (default {DEFAULT_PROVIDER}); 'any': OpenRouter routing")
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    parser.add_argument("--evidence-from", type=Path,
                        help="generations of a server run with the evidence (default: <output dir>/generations.jsonl)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="send only the first N pending requests (a quick test)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = ExperimentConfig()
    if args.output_dir:
        config = dataclasses.replace(config, output_dir=args.output_dir.resolve())
    evidence_path = (args.evidence_from or config.generations_path).resolve()
    sample, jobs = plan(config, args.per_dataset, args.strategies, evidence_path)

    provider = None if args.provider == "any" else args.provider
    out = config.output_dir / "openrouter" / f"{args.model.replace('/', '__')}__{args.provider}"
    generations = out / "generations.jsonl"
    done = {(r["id"], r["generation_strategy"]) for r in read_jsonl(generations)} if generations.exists() else set()
    pending = [job for job in jobs if (job["source"]["id"], job["strategy"]) not in done]
    print(f"{len(sample)} messages ({args.per_dataset} per dataset) x {len(args.strategies)} systems = "
          f"{len(jobs)} requests to {args.model}; {len(jobs) - len(pending)} already done.")
    if args.limit is not None:
        pending = pending[:args.limit]
        print(f"--limit {args.limit}: sending {len(pending)} of them.")
    if args.dry_run:
        example = pending[0] if pending else jobs[0]
        print(f"\nExample ({example['source']['id']}, {example['strategy']}):\n--- SYSTEM\n"
              f"{example['system_prompt']}\n--- USER\n{example['prompt']}")
        return

    api_key = load_api_key()
    usage_before = key_usage(api_key)
    print_key_usage("Key usage before", usage_before)
    manifest = {
        "created_at": now(), "model": args.model, "provider": args.provider, "strategies": args.strategies,
        "per_dataset": args.per_dataset, "seed": config.sample_seed,
        "messages": [{"id": item["id"], "source": item["source"]} for item in sample],
        "prompt_style": config.prompt_style, "label_in_prompt": config.label_in_prompt,
        "request_example": request_body(args.model, provider, jobs[0], config),
        "evidence_source": {"path": str(evidence_path.relative_to(PROJECT_ROOT)), "sha256": file_sha256(evidence_path)},
        "git": git_state(PROJECT_ROOT), "key_usage_before": usage_before,
    }
    out.mkdir(parents=True, exist_ok=True)
    # One entry per run in "runs" (a manifest of a single run, as written before, becomes the first).
    manifest_path = out / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    runs = previous.get("runs", [previous] if previous else [])
    runs.append(manifest)
    save_json(manifest_path, {"runs": runs})

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(generate, api_key, args.model, provider, job, config) for job in pending]
        for count, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            with lock:
                append_record(generations, record)
            if len(futures) <= 5:  # a quick test: show what came back
                usage = record["usage"] or {}
                print(f"\n[{record['id']}, {record['generation_strategy']}] status {record['status']}, "
                      f"provider {record['provider']}, finish {record['finish_reason']}, valid JSON "
                      f"{record['response_format_valid']}, tokens {usage.get('prompt_tokens')} in / "
                      f"{usage.get('completion_tokens')} out, cost {usage.get('cost')} $\n"
                      f"HS: {record['hateful_message']}\nRaw response: {record['raw_response']}\n"
                      f"Counter-speech: {record['generated_counter_speech']}\n")
            if count % 20 == 0 or count == len(futures):
                print(f"{count}/{len(futures)} generated")

    usage_after = key_usage(api_key)
    print_key_usage("Key usage after", usage_after)
    manifest.update({"finished_at": now(), "key_usage_after": usage_after})
    save_json(manifest_path, {"runs": runs, "totals": totals(generations)})
    print(f"Totals: {totals(generations)}")
    print(f"Generations written to {generations}")


if __name__ == "__main__":
    main()
