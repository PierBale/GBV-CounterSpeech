"""Counter-speech ablation: k x evidence x EDOS in retrieval x EDOS in generation (docs/ablation_counterspeech.md).

Systems (per dataset), named k<k>[_<evidence>][_edosR][_edosG]:
  k = 1..5   x evidence (paragraph: chunks of the whole document base; card_paragraph: the chunks the
             cards were made from, optional; argument: the evidence of the cards)
             x EDOS in retrieval (no / yes) x EDOS in generation (no / yes);
  k = 0      zero-shot, with or without the EDOS category in the prompt.
With the default evidence (paragraph, argument): 5 x 2 x 2 x 2 + 2 = 42 systems.

Evidence: the top-k of the context-relevance rankings (context_relevance.py retrieve, retriever qwen3 by
default), so the generator sees exactly the passages judged for context relevance; the top-k of a
system is a prefix of its top-(k+1). EDOS in retrieval = the label setting of the same evidence:
  paragraph       chunks       -> chunks_label_query (category + definition + message as the query)
  card_paragraph  card_chunks  -> card_chunks_label  (pool: the chunks of the cards of the category)
  argument        cards        -> cards_label        (pool: the 15 cards of the category)
EDOS in generation = the category (name and definition) in the prompt, "GBV:" line. The category is
the one predicted by M7-FE (both datasets), as in the retrieval settings.
Prompts: guidelines_v5 (generation/prompts.py), at most 2 sentences, JSON {"counter_speech": ...}.
Messages (default: all): EDOS sexist test messages (970) and Multi-Target CONAN target WOMEN, dev + test
of our 20/80 split (112 + 448 = 560, every unique message); --messages-per-dataset N takes the first N
of each dataset in the rankings (same seed-42 sample as the context relevance, so N is a prefix).
The 3 few-shot messages of the context-relevance judge come from dev: leave them out when the
context relevance of these rankings is evaluated.
"""

from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path

from unito_amazon.card_creation.io import read_jsonl
from unito_amazon.generation.prompts import (
    GuidelinesV5CategoryCounterSpeechPrompt,
    GuidelinesV5CategoryRAGCounterSpeechPrompt,
    GuidelinesV5CounterSpeechPrompt,
    GuidelinesV5RAGCounterSpeechPrompt,
)
from unito_amazon.retrieval.schema import Document, RetrievalResult

from .config import PROJECT_ROOT, ExperimentConfig
from .data import label_code
from .retrieval import card_documents, chunk_documents, label_definitions

# Generators (HuggingFace, greedy decoding). "enabled": False -> refused unless switched on here.
GENERATORS = {
    "qwen3.5-9b": {"model": "Qwen/Qwen3.5-9B", "dtype": "bfloat16", "batch_size": 16, "enabled": False},
    # 235B parameters (22B active): several GPUs (device_map="auto"); in bfloat16 about 470 GB of weights.
    "qwen3-235b-a22b-2507": {"model": "Qwen/Qwen3-235B-A22B-Instruct-2507", "dtype": "bfloat16", "batch_size": 8,
                             "enabled": True},
    # 26B parameters (4B active), about 52 GB in bfloat16: fits one 80 GB GPU (Gemma 4 path of HuggingFaceLLM).
    "gemma-4-26b-a4b": {"model": "google/gemma-4-26B-A4B-it", "dtype": "bfloat16", "batch_size": 16,
                        "enabled": True},
}

# evidence -> (setting without EDOS, setting with EDOS in retrieval, evidence kind of the prompt)
EVIDENCE = {
    "paragraph": ("chunks", "chunks_label_query", "chunk"),
    "card_paragraph": ("card_chunks", "card_chunks_label", "chunk"),
    "argument": ("cards", "cards_label", "card"),
}


@dataclass(frozen=True)
class AblationConfig:
    rankings_dir: Path = PROJECT_ROOT / "data" / "context_relevance_ablation"
    output_dir: Path = PROJECT_ROOT / "data" / "counterspeech_ablation"
    retriever: str = "qwen3"
    datasets: tuple[str, ...] = ("edos", "multiconan")
    # dataset -> splits of the rankings whose messages are generated (MultiCONAN dev + test = all 560).
    splits: dict = field(default_factory=lambda: {"edos": ("test",), "multiconan": ("dev", "test")})
    messages_per_dataset: int | None = None  # None: every message of those splits
    k_values: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    evidence: tuple[str, ...] = ("paragraph", "argument")
    max_new_tokens: int = 256
    max_sentences: int = 2
    language: str = "English"
    device: str | None = None
    # Chunks and cards of the experiment (category names and definitions; chunk texts for the checks).
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    def generations_path(self, generator: str) -> Path:
        return self.output_dir / generator / "generations.csv"

    def as_dict(self) -> dict:
        return {key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(self).items() if key != "experiment"}


def system_name(k: int, evidence: str | None, edos_retrieval: bool, edos_generation: bool) -> str:
    return (f"k{k}" + (f"_{evidence}" if evidence else "") + ("_edosR" if edos_retrieval else "")
            + ("_edosG" if edos_generation else ""))


def systems(config: AblationConfig) -> list[dict]:
    unknown = set(config.evidence) - set(EVIDENCE)
    if unknown:
        raise ValueError(f"Unknown evidence {sorted(unknown)}; choose from {sorted(EVIDENCE)}.")
    result = []
    for k in config.k_values:
        if k == 0:
            options = [(None, False, generation) for generation in (False, True)]
        else:
            options = list(product(config.evidence, (False, True), (False, True)))
        for evidence, edos_retrieval, edos_generation in options:
            setting = EVIDENCE[evidence][int(edos_retrieval)] if evidence else None
            result.append({"system": system_name(k, evidence, edos_retrieval, edos_generation), "k": k,
                           "evidence": evidence, "retrieval_setting": setting, "edos_retrieval": edos_retrieval,
                           "edos_generation": edos_generation})
    return result


def build_prompt(config: AblationConfig, system: dict):
    options = {"language": config.language, "max_sentences": config.max_sentences, "cite_source": False}
    if system["k"] == 0:
        return (GuidelinesV5CategoryCounterSpeechPrompt if system["edos_generation"]
                else GuidelinesV5CounterSpeechPrompt)(**options)
    prompt_class = (GuidelinesV5CategoryRAGCounterSpeechPrompt if system["edos_generation"]
                    else GuidelinesV5RAGCounterSpeechPrompt)
    return prompt_class(**options, evidence_count=system["k"], evidence_kind=EVIDENCE[system["evidence"]][2])


def load_rankings(config: AblationConfig) -> tuple[list[dict], dict, dict]:
    """Messages (first N per dataset, in sample order), passages by id, and
    (message id, setting) -> ranking of config.retriever."""
    items_path = config.rankings_dir / "items.json"
    if not items_path.exists():
        raise FileNotFoundError(f"{items_path} not found: run `context_relevance.py retrieve "
                                f"--output-dir {config.rankings_dir} --splits dev test "
                                f"--messages-per-split all` first (GPU).")
    import json

    items = json.loads(items_path.read_text(encoding="utf-8"))["items"]
    messages = []
    for dataset in config.datasets:
        splits = config.splits[dataset]
        pool = [item for item in items if item["source"] == dataset and item["split"] in splits]
        n = len(pool) if config.messages_per_dataset is None else config.messages_per_dataset
        if len(pool) < n:
            raise ValueError(f"{dataset} {'+'.join(splits)}: {len(pool)} messages in {config.rankings_dir}, "
                             f"{n} requested.")
        messages += pool[:n]
    passages = {passage["id"]: passage for passage in read_jsonl(config.rankings_dir / "passages.jsonl")}
    rankings = {(r["message_id"], r["setting"]): r for r in read_jsonl(config.rankings_dir / "rankings.jsonl")
                if r["retriever"] == config.retriever}
    return messages, passages, rankings


def evidence_for(ranking: dict, passages: dict, k: int) -> list[RetrievalResult]:
    if len(ranking["ranking"]) < k:
        raise ValueError(f"{ranking['message_id']} {ranking['setting']}: only {len(ranking['ranking'])} passages, k={k}.")
    results = []
    for entry in ranking["ranking"][:k]:
        passage = passages[entry["id"]]
        metadata = {"evidence_type": "card" if passage["corpus"] == "cards" else "chunk",
                    "chunk_id": passage.get("chunk_id") or passage["id"], "card_id": passage.get("card_id"),
                    "source_file": passage.get("source_file"), "edos_label": passage.get("edos_label")}
        results.append(RetrievalResult(document=Document(id=passage["id"], text=passage["text"], metadata=metadata),
                                       score=entry["score"], rank=entry["rank"], retriever_name=ranking["retriever"]))
    return results


def plan_requests(config: AblationConfig) -> list[dict]:
    """Every (message, system): system and user prompt, evidence and EDOS category."""
    messages, passages, rankings = load_rankings(config)
    chunks = chunk_documents(config.experiment)
    definitions = label_definitions(card_documents(config.experiment, chunks))
    planned = systems(config)
    prompts = {system["system"]: build_prompt(config, system) for system in planned}
    requests = []
    for item in messages:
        category = definitions[label_code(item["predicted_edos_label"])]
        for system in planned:
            prompt = prompts[system["system"]]
            results = []
            if system["k"]:
                ranking = rankings.get((item["id"], system["retrieval_setting"]))
                if ranking is None:
                    raise ValueError(f"No {config.retriever} ranking for {item['id']} {system['retrieval_setting']} "
                                     f"in {config.rankings_dir}.")
                results = evidence_for(ranking, passages, system["k"])
            args = ([results] if prompt.uses_evidence else []) + ([category] if prompt.uses_category else [])
            requests.append({"item": item, **system, "system_prompt": prompt.system_prompt,
                             "prompt": prompt.build(item["hateful_message"], *args), "results": results,
                             "context": prompt.format_retrieval_context(results) if prompt.uses_evidence else "",
                             "category_in_prompt": list(category) if prompt.uses_category else None,
                             "retrieval_query": ranking["query"] if system["k"] else None})
    return requests


# generations.csv: one row per message and system. The prompts are not stored (they follow from the
# rankings and the code, see `counterspeech_ablation.py plan`): prompt_sha256 checks them on resume;
# the evidence is stored as passage ids (texts in the rankings' passages.jsonl, see read_generations).
CSV_FIELDS = ("id", "source", "split", "edos_label", "predicted_edos_label", "hateful_message", "system", "k",
              "evidence_type", "retrieval_setting", "retriever", "edos_retrieval", "edos_generation", "evidence_ids",
              "generated_counter_speech", "response_format_valid", "raw_response_if_invalid", "prompt_sha256",
              "input_tokens", "output_tokens", "evidence_tokens", "generation_model", "generated_at")


def prompt_sha256(request: dict) -> str:
    import hashlib

    return hashlib.sha256((request["system_prompt"] + "\x00" + request["prompt"]).encode("utf-8")).hexdigest()


def read_rows(path: Path) -> list[dict]:
    import csv

    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_generations(path: Path, passages_path: Path | None = None) -> list[dict]:
    """The rows of generations.csv as the records of quality.py (generation_strategy, evidence texts);
    passages: the rankings' passages.jsonl named in manifest.json (or passages_path)."""
    import json

    if passages_path is None:
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        passages_path = Path(manifest["rankings"]["passages.jsonl"])
        if not passages_path.is_absolute():  # a subset's manifest (ablation_subset.py): relative to the project
            passages_path = PROJECT_ROOT / passages_path
    passages = {passage["id"]: passage for passage in read_jsonl(passages_path)}
    records = []
    for row in read_rows(path):
        evidence = []
        for passage_id in filter(None, row["evidence_ids"].split("|")):
            passage = passages[passage_id]
            evidence.append({"id": passage_id, "text": passage["text"],
                             "metadata": {"chunk_id": passage.get("chunk_id") or passage_id,
                                          "card_id": passage.get("card_id")}})
        records.append({**row, "generation_strategy": row["system"], "k": int(row["k"]), "evidence": evidence,
                        "response_format_valid": row["response_format_valid"] == "True", "status": "ok"})
    return records


def run_generation(config: AblationConfig, generator: str, limit: int | None = None,
                   batch_size: int | None = None) -> None:
    """Generate every pending (message, system) with one generator; resumes from generations.csv.
    limit: only the first N pending requests (a quick test)."""
    import csv
    import gc
    import platform
    from datetime import datetime, timezone

    from unito_amazon.card_creation.io import write_json
    from unito_amazon.generation.context_stats import measure_context
    from unito_amazon.generation.schema import parse_counter_narrative
    from unito_amazon.llm.schema import LLMGenerationConfig

    from .generation import git_state, package_versions

    if generator not in GENERATORS:
        raise ValueError(f"Unknown generator {generator!r}; choose from {sorted(GENERATORS)}.")
    spec = GENERATORS[generator]
    if not spec["enabled"]:
        raise ValueError(f"{generator} is disabled: set GENERATORS[{generator!r}]['enabled'] = True in "
                         f"{Path(__file__).name} to use it.")
    batch_size = batch_size or spec["batch_size"]
    path = config.generations_path(generator)
    requests = plan_requests(config)
    done = {(row["id"], row["system"]): row["prompt_sha256"] for row in read_rows(path)}
    pending = []
    for request in requests:
        previous = done.get((request["item"]["id"], request["system"]))
        if previous is None:
            pending.append(request)
        elif previous != prompt_sha256(request):
            raise ValueError(f"{path} was generated with different prompts ({request['item']['id']}, "
                             f"{request['system']}); use another --output-dir.")
    print(f"{generator}: {len(requests)} generations planned, {len(requests) - len(pending)} already done, "
          f"{len(pending)} to generate" + (f" (only the first {limit})" if limit is not None else "") + ".")
    if limit is not None:
        pending = pending[:limit]
    generation_config = {"max_new_tokens": config.max_new_tokens, "do_sample": False, "repetition_penalty": 1.0}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path.parent / "manifest.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "generator": generator, **spec,
        "batch_size": batch_size, "config": config.as_dict(), "systems": systems(config),
        "rankings": {name: str(config.rankings_dir / name) for name in ("items.json", "passages.jsonl", "rankings.jsonl")},
        "system_prompts": sorted({request["system_prompt"] for request in requests}),
        "generation_config": generation_config, "requests": len(requests),
        "git": git_state(), "python": platform.python_version(),
        "libraries": package_versions("torch", "transformers"),
    })
    if not pending:
        return

    # Batches share the system prompt; prompts of similar length together (less padding).
    pending.sort(key=lambda r: (r["system_prompt"], len(r["prompt"])))
    batches = []
    for request in pending:
        if batches and len(batches[-1]) < batch_size and batches[-1][0]["system_prompt"] == request["system_prompt"]:
            batches[-1].append(request)
        else:
            batches.append([request])

    from unito_amazon.llm.factory import LLMFactory

    llm = LLMFactory.create({"provider": "huggingface", "model_name": spec["model"], "device": config.device,
                             "dtype": spec["dtype"]})
    tokenizer = getattr(llm.tokenizer, "tokenizer", llm.tokenizer)
    # Thinking off: HuggingFaceLLM passes enable_thinking=False to the chat template; Qwen3.5 thinks by
    # default, and with enable_thinking=False its template ends the prompt with an empty
    # "<think>\n\n</think>\n\n" block. Stop if the formatted prompt opens a think block it does not close.
    example = llm._apply_chat_template(prompt=batches[0][0]["prompt"], system_prompt=batches[0][0]["system_prompt"])
    (path.parent / "chat_template_example.txt").write_text(example, encoding="utf-8")
    if "<think>" in example and not example.rstrip().endswith("</think>"):
        raise RuntimeError(f"Thinking is not disabled: the formatted prompt ends with {example[-60:]!r} "
                           f"(see {path.parent / 'chat_template_example.txt'}).")
    print(f"Chat template OK, the prompt ends with {example[-40:]!r}")
    generated, thinking = 0, 0
    new_file = not path.exists() or path.stat().st_size == 0
    try:
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            if new_file:
                writer.writeheader()
            for batch in batches:
                llm_config = LLMGenerationConfig(**generation_config, system_prompt=batch[0]["system_prompt"])
                response = llm.generate_batch([r["prompt"] for r in batch], config=llm_config)
                tokens_in = response.metadata.get("input_tokens") or [None] * len(batch)
                tokens_out = response.metadata.get("output_tokens") or [None] * len(batch)
                for request, raw, n_in, n_out in zip(batch, response.texts, tokens_in, tokens_out, strict=True):
                    text, valid = parse_counter_narrative(raw)
                    thinking += "<think>" in raw or "</think>" in raw
                    item = request["item"]
                    context = measure_context(request["prompt"], len(request["results"]), tokenizer, spec["model"],
                                              request["context"])
                    writer.writerow({
                        "id": item["id"], "source": item["source"], "split": item["split"],
                        "edos_label": item.get("gold_edos_label"), "predicted_edos_label": item["predicted_edos_label"],
                        "hateful_message": item["hateful_message"], "system": request["system"], "k": request["k"],
                        "evidence_type": request["evidence"], "retrieval_setting": request["retrieval_setting"],
                        "retriever": config.retriever if request["k"] else None,
                        "edos_retrieval": request["edos_retrieval"], "edos_generation": request["edos_generation"],
                        "evidence_ids": "|".join(result.document.id for result in request["results"]),
                        "generated_counter_speech": text, "response_format_valid": valid,
                        "raw_response_if_invalid": None if valid else raw, "prompt_sha256": prompt_sha256(request),
                        "input_tokens": n_in, "output_tokens": n_out, "evidence_tokens": context["tokens"],
                        "generation_model": spec["model"], "generated_at": datetime.now(timezone.utc).isoformat(),
                    })
                stream.flush()
                generated += len(batch)
                print(f"[{generator}] {generated}/{len(pending)} generated"
                      + (f" ({thinking} with a think block!)" if thinking else ""))
    finally:
        llm.destroy()
        gc.collect()
    print(f"Generations written to {path}")


def reparse_generations(path: Path) -> None:
    """Parse again, with the current parse_counter_narrative, the rows whose response was not valid
    JSON (raw_response_if_invalid is kept, so what the model wrote stays visible); the file is
    first copied to generations.before_reparse.csv (once)."""
    import csv
    import shutil

    from unito_amazon.generation.schema import parse_counter_narrative

    rows = read_rows(path)
    backup = path.with_name(path.stem + ".before_reparse.csv")
    if not backup.exists():
        shutil.copy2(path, backup)
    fixed, still = 0, []
    for row in rows:
        if row["response_format_valid"] == "True":
            continue
        text, valid = parse_counter_narrative(row["raw_response_if_invalid"])
        if valid:
            row["generated_counter_speech"], row["response_format_valid"] = text, "True"
            fixed += 1
        else:
            still.append(row)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    print(f"{path}: {fixed} responses recovered, {len(still)} still not valid (backup: {backup.name}).")
    for row in still:
        print(f"  {row['id']} {row['system']}: {row['raw_response_if_invalid'][:150]!r}")
