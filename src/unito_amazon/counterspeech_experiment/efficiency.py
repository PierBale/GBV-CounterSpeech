"""Computational efficiency of the systems (GPU, server): for each system, per message, the
online cost of answering one hateful message, measured one request at a time (batch size 1):

  retrieval   query embedding + search of the system's index (zero-shot: none):
                RAG               the message over the chunks (top-k)
                RAG + EDOS        the category + definition + message over the chunks (top-k)
                Card-RAG          the message over the cards (top-k)
                Card-RAG + EDOS   the message over the cards, then the cards of the label (top-k)
  generation  the generator on the same prompt as the generate stage: latency, input / output /
              evidence tokens, peak GPU memory

Not included: the EDOS label of the + EDOS systems (M7-FE, computed once for every message) and the
offline costs (indexing; for the cards, their generation: see the costs.json of the card run).
The embedding model and the generator are loaded one after the other, so each phase has its own peak
memory (torch.cuda.max_memory_allocated; reserved memory is also recorded).

Messages: the first per_dataset of the experiment sample (seed 42). Requests alternate the systems
message by message, after `warmup` unrecorded requests. Writes to <output dir>/efficiency/:
  efficiency.jsonl   one record per message and system
  summary.json       per system: mean / median / p90 latencies, mean tokens, peak memory
  manifest.json      hardware, models (parameters, dtype), settings, library versions
"""

import dataclasses
import gc
import platform
import statistics
import time
from datetime import datetime, timezone

import torch

from unito_amazon.card_creation.io import write_json, write_jsonl
from unito_amazon.generation.context_stats import measure_context
from unito_amazon.llm.schema import LLMGenerationConfig

from .config import ExperimentConfig, strategies_for
from .data import attach_predicted_labels, build_subset, label_code
from .generation import git_state, package_versions, plan_requests
from .retrieval import ExperimentRetrievers, label_query


def synchronized_seconds(function) -> tuple[float, object]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - start, result


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def memory_gb() -> dict:
    if not torch.cuda.is_available():
        return {"allocated": None, "peak_allocated": None, "peak_reserved": None}
    return {"allocated": torch.cuda.memory_allocated() / 2**30,
            "peak_allocated": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved": torch.cuda.max_memory_reserved() / 2**30}


def retrieval_operation(retrievers: ExperimentRetrievers, strategy: str, item: dict, k: int):
    """The retrieval a deployed system would run for one message (None: no retrieval)."""
    message = item["hateful_message"]
    if strategy == "zero_shot":
        return None
    if strategy == "rag":
        return lambda: retrievers.chunk_retriever.retrieve(message, top_k=k)
    if strategy == "rag_label_query":
        query = label_query(retrievers.definitions[label_code(item["predicted_edos_label"])], message)
        return lambda: retrievers.chunk_retriever.retrieve(query, top_k=k)
    if strategy == "card_rag":
        return lambda: retrievers.card_retriever.retrieve(message, top_k=k)
    if strategy == "card_rag_label":
        code = label_code(item["predicted_edos_label"])

        def card_rag_label():
            ranked = retrievers.card_retriever.retrieve(message, top_k=len(retrievers.cards))
            return [r for r in ranked if r.document.metadata["edos_label_code"] == code][:k]
        return card_rag_label
    raise ValueError(f"No efficiency measurement for {strategy}.")


def describe(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "p90": ordered[min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))],
            "min": ordered[0], "max": ordered[-1]}


def run_efficiency(config: ExperimentConfig, per_dataset: int = 25, warmup: int = 3) -> None:
    out = config.output_dir / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    sample = build_subset(dataclasses.replace(config, sample_size=per_dataset))["items"]
    items = attach_predicted_labels(sample, config)
    k = config.top_k
    records = {}

    # 1. Retrieval: embedding model only.
    retrievers = ExperimentRetrievers(config)
    reset_peak()
    load_seconds, _ = synchronized_seconds(retrievers.load)
    try:
        operations = [(item, strategy, retrieval_operation(retrievers, strategy, item, k))
                      for item in items for strategy in strategies_for(item["source"], config.strategies)]
        for _, _, operation in [op for op in operations if op[2] is not None][:warmup]:
            operation()
        reset_peak()
        for item, strategy, operation in operations:
            seconds = synchronized_seconds(operation)[0] if operation is not None else 0.0
            records[(item["id"], strategy)] = {"id": item["id"], "source": item["source"], "system": strategy,
                                               "retrieval_seconds": seconds}
        retrieval_memory = memory_gb()
        print(f"Retrieval timed: {len(operations)} requests.")
        # The prompts of the generate stage, with the same retrievers.
        requests, retrieval_metadata = plan_requests(config, items, retrievers)
    finally:
        retrievers.close()
        del retrievers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Generation: the generator only, one request at a time.
    from unito_amazon.llm.factory import LLMFactory

    reset_peak()
    llm = LLMFactory.create({"provider": "huggingface", "model_name": config.generator_model,
                             "device": config.device, "dtype": config.generator_dtype})
    weights = memory_gb()["allocated"]
    parameters = sum(p.numel() for p in llm.model.parameters())
    tokenizer = getattr(llm.tokenizer, "tokenizer", llm.tokenizer)
    generation_config = {"max_new_tokens": config.max_new_tokens, "do_sample": False, "repetition_penalty": 1.0}
    peak_generation = {"peak_allocated": 0.0, "peak_reserved": 0.0}
    try:
        for request in requests[:warmup]:
            llm.generate_batch([request["prompt"]], config=LLMGenerationConfig(
                **generation_config, system_prompt=request["system_prompt"]))
        for position, request in enumerate(requests, start=1):
            llm_config = LLMGenerationConfig(**generation_config, system_prompt=request["system_prompt"])
            reset_peak()
            seconds, response = synchronized_seconds(lambda: llm.generate_batch([request["prompt"]], config=llm_config))
            memory = memory_gb()
            for key in peak_generation:
                if memory[key] is not None:
                    peak_generation[key] = max(peak_generation[key], memory[key])
            context = measure_context(request["prompt"], len(request["results"]), tokenizer,
                                      config.generator_model, request["context"])
            record = records[(request["item"]["id"], request["strategy"])]
            record.update({
                "generation_seconds": seconds,
                "end_to_end_seconds": record["retrieval_seconds"] + seconds,
                "input_tokens": response.metadata["input_tokens"][0],
                "output_tokens": response.metadata["output_tokens"][0],
                "evidence_tokens": context["tokens"], "evidence_count": context["evidence_count"],
                "peak_allocated_gb": memory["peak_allocated"], "peak_reserved_gb": memory["peak_reserved"],
            })
            if position % 50 == 0 or position == len(requests):
                print(f"Generation timed: {position}/{len(requests)}")
    finally:
        llm.destroy()
        gc.collect()

    rows = list(records.values())
    write_jsonl(out / "efficiency.jsonl", rows)
    summary = {}
    for strategy in config.strategies:
        group = [row for row in rows if row["system"] == strategy]
        if not group:
            continue
        summary[strategy] = {
            "requests": len(group),
            **{f"{key}": describe([row[key] for row in group])
               for key in ("retrieval_seconds", "generation_seconds", "end_to_end_seconds",
                           "input_tokens", "output_tokens", "evidence_tokens")},
            "peak_allocated_gb": max(row["peak_allocated_gb"] or 0 for row in group),
        }
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "config": config.as_dict(),
        "per_dataset": per_dataset, "messages": len(items), "warmup_requests": warmup, "batch_size": 1,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "generator": {"model": config.generator_model, "dtype": config.generator_dtype, "parameters": parameters,
                      "weights_gb": weights, "peak_allocated_gb": peak_generation["peak_allocated"],
                      "peak_reserved_gb": peak_generation["peak_reserved"], "generation_config": generation_config},
        "embedding": {"model": config.embedding_model, "load_seconds": load_seconds,
                      "peak_allocated_gb": retrieval_memory["peak_allocated"],
                      "peak_reserved_gb": retrieval_memory["peak_reserved"],
                      "chunks": retrieval_metadata["chunk_count"], "cards": retrieval_metadata["card_count"]},
        "git": git_state(), "python": platform.python_version(),
        "libraries": package_versions("torch", "transformers", "sentence-transformers", "faiss-cpu", "faiss-gpu"),
    })
    print(f"Efficiency written to {out} (summary.json)")
    for strategy, values in summary.items():
        print(f"{strategy:18s} retrieval {values['retrieval_seconds']['mean']:.3f}s  generation "
              f"{values['generation_seconds']['mean']:.2f}s  input {values['input_tokens']['mean']:.0f} tok  "
              f"output {values['output_tokens']['mean']:.0f} tok")
