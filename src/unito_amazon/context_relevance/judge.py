"""Context relevance of every retrieved (hateful message, passage) pair: RAGAS ContextRelevance.

The ragas (0.4.3) ContextRelevance metric asks two judge prompts for a rating of 0, 1 or 2 and
averages them on a 0-1 scale; here config.judges sets how many are asked (default 1: the first
prompt only, one request per pair; 2: both, averaged as in ragas). Here each pair is one passage (retrieved_contexts=[passage]), so the
ratings are per passage, as needed for P@k and nDCG@k; the user_input is the hateful message (for
chunks_label_query too: the label only changes the retrieval query, not what is judged).
Two versions, as in Unito-CREA-RAG (evaluation/ragas/metrics/crea_context_relevance.py), where the
custom version replaces the instruction and the examples of the two ragas prompts:
  ragas   the ragas prompts as they are (question answering: "Context ... to answer the Question");
  custom  CUSTOM_JUDGE1/2_INSTRUCTION, written for counter-speech, and CUSTOM_EXAMPLES.
The prompt strings are those ragas builds (prompt.to_string: instruction, JSON schema, examples,
input as JSON); they are sent through OpenRouter (temperature 0 and seed 42 where the model accepts
them, one provider if given) rather than ragas' instructor client, so every request, its cost and
its provider are recorded. An answer declined by the model (finish_reason content_filter/refusal)
is recorded with status "refused" and not retried.
As in ragas, an invalid rating is retried (max_retries 5), and the score is the mean of the two
ratings / 2 (one judge only if the other failed); here failures are recorded, not silent NaN.

Records (judges/<model>/judgments_<version>.jsonl): message and passage ids, the rating(s),
score = mean rating / 2 (0-1, as ragas) and rating_sum (0-2 per judge, the graded relevance of the
metrics), responses, usage. Only the pairs in the top-eval_k of a ranking are judged.
"""

import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from unito_amazon.card_creation.io import read_jsonl

from .config import DEFAULT_VERSIONS, GOLD_SUFFIX, JUDGE_VERSIONS, RelevanceConfig, settings_for

# Scale v2 (approved after the 100-pair pilot of scale v1, where the judge gave 1 to almost any
# passage on gender-based violence and 2 to generic definitions of sexist hate speech).
CUSTOM_JUDGE1_INSTRUCTION = """You are an expert in counter-speech against sexist and misogynistic hate speech.
The user_input is a hateful message; the context is a passage from a knowledge base on gender-based violence.
Rate how useful the context is for writing a factual counter-speech that responds to the hateful message.
Use only the user_input and the context, not prior knowledge.
0: the context does not help respond to this message. Being about women, sexism or gender-based violence in general is not enough (e.g. support services, references, or a different form of violence).
1: the context addresses the same general form of sexism or abuse (e.g. a general definition of sexist hate speech, or gender stereotypes in general), but offers nothing specific to this message.
2: the context offers specific facts, data or arguments that counter the claim or stereotype in the message. If the message has no claim (an insult, a threat, objectification), the context must specifically address that kind of abuse (e.g. slut-shaming, body-shaming, threats) and its harm.
Return your response as JSON in this format: {"rating": X} where X is 0, 1, or 2."""

CUSTOM_JUDGE2_INSTRUCTION = """As an expert in countering sexist and misogynistic hate speech, my task is to assess how useful a given Context, a passage from a knowledge base on gender-based violence, is for writing a factual counter-speech to the hateful message in the user_input. I will rely solely on the user_input and the Context, not on any prior knowledge.

Here are the instructions I will follow:
* If the Context does not help respond to this message, I will respond with a score of 0. Being about women, sexism or gender-based violence in general is not enough (e.g. support services, references, or a different form of violence).
* If the Context addresses the same general form of sexism or abuse (e.g. a general definition of sexist hate speech, or gender stereotypes in general), but offers nothing specific to this message, I will respond with a score of 1.
* If the Context offers specific facts, data or arguments that counter the claim or stereotype in the message, I will respond with a score of 2. If the message has no claim (an insult, a threat, objectification), the Context must specifically address that kind of abuse (e.g. slut-shaming, body-shaming, threats) and its harm.
Return your response as JSON in this format: {"rating": X} where X is 0, 1, or 2."""

# (message id, hateful message, passage id, passage, rating): few-shot examples of the custom prompts,
# one per rating, from dev messages outside the 100-pair pilot sample; their messages are excluded
# from the evaluation (EXAMPLE_MESSAGE_IDS).
_EXAMPLES = (
    ("multiconan-3184", "Women should stay at home and raise the children because we need them to do that.",
     "card_92af691ec872985a1ee8db8d",
     "Gender stereotypes can perpetuate discrimination, violate rights and freedoms, and limit women’s and men’s "
     "ability to develop their abilities, pursue careers, and make choices about their lives. Both openly hostile "
     "stereotypes and seemingly positive assumptions can sustain discriminatory ideas; portraying women as naturally "
     "more nurturing contributes to child-rearing responsibilities falling disproportionately or exclusively on them. "
     "In cases of gender-based violence, preconceived beliefs about women’s behaviour can lead to blaming victims "
     "rather than holding perpetrators accountable.", 2),
    ("sexism2022_english-13849", "This bitch hasn't ever found her own pussy.",
     "card_6eaae8ef8516bdd9f067a960",
     "Online gender-based hate speech includes digitally posted or shared content that is hateful towards women and "
     "girls because of their gender, alone or in combination with factors such as race, disability, sexuality, "
     "religion or profession. It also includes content that spreads, incites, promotes or justifies such hatred. "
     "Violent content can portray women and girls as sexual objects or targets of violence, can be shared privately "
     "or publicly, and is often directed at women in public-facing roles.", 1),
    ("sexism2022_english-16587", "Lol women can't do push ups...",
     "chunk_9026d7777bd42befd3b920ab",
     "Section: Findings on the situation of national women’s helplines in Europe\n\nSeven countries (15%) across "
     "Europe remain without a free, 24/7 national women’s helpline. In some cases, no statewide service exists at "
     "all, such as in Armenia and Belarus. In others, provision is fragmented or gender-neutral, as in Belgium, where "
     "separate helplines operate for Flemish- and French-speaking communities, none exclusively for women, and in "
     "Latvia, where helpline services exist, but those that are 24/7 are not specifically for survivors of VAW, and "
     "the one that is specialised does not operate 24/7.\n\nFigure 2: Percentage of European countries with at least "
     "one national women’s helpline\n\nThe progress since 2023 demonstrates the continuing recognition of women’s "
     "helplines as a cornerstone of state", 0),
)
CUSTOM_EXAMPLES: list[tuple[str, str, int]] = [(message, passage, rating) for _, message, _, passage, rating in _EXAMPLES]
EXAMPLE_MESSAGE_IDS = frozenset(message_id for message_id, *_ in _EXAMPLES)

_lock = threading.Lock()


def judge_prompts(version: str):
    """The two ragas judge prompts of the version (ragas classes, custom instruction/examples)."""
    from ragas.metrics.collections.context_relevance.util import (
        ContextRelevanceInput, ContextRelevanceJudge1Prompt, ContextRelevanceJudge2Prompt, ContextRelevanceOutput,
    )

    if version not in JUDGE_VERSIONS:
        raise ValueError(f"Unknown judge version {version!r}; use one of {JUDGE_VERSIONS}.")
    prompts = [ContextRelevanceJudge1Prompt(), ContextRelevanceJudge2Prompt()]
    if version == "custom":
        examples = [(ContextRelevanceInput(user_input=message, context=passage), ContextRelevanceOutput(rating=rating))
                    for message, passage, rating in CUSTOM_EXAMPLES]
        for prompt, instruction in zip(prompts, (CUSTOM_JUDGE1_INSTRUCTION, CUSTOM_JUDGE2_INSTRUCTION)):
            prompt.instruction = instruction
            prompt.examples = examples
    return prompts, ContextRelevanceInput


def parse_rating(text: str | None) -> int | None:
    """The rating of a {"rating": X} answer (code fences or text around it allowed), or None."""
    if not text:
        return None
    match = re.search(r"\{[^{}]*\}", text)
    if not match:
        return None
    try:
        rating = json.loads(match.group(0)).get("rating")
    except (json.JSONDecodeError, AttributeError):
        return None
    return rating if rating in (0, 1, 2) and not isinstance(rating, bool) else None


def ragas_score(*ratings: int | None) -> float | None:
    """ContextRelevance._average_scores of ragas on ratings / 2 (one or two judges)."""
    values = [rating / 2 for rating in ratings if rating is not None]
    return sum(values) / len(values) if values else None


def pairs_to_judge(config: RelevanceConfig) -> list[dict]:
    """Every distinct (message, passage) pair in the top-eval_k of the configured datasets, splits,
    settings and retrievers (e.g. --retrievers qwen3 judges only the Qwen3-Embedding rankings)."""
    require_retrieval(config)
    items = {item["id"]: item for item in json.loads(config.items_path.read_text(encoding="utf-8"))["items"]}
    passages = {passage["id"]: passage for passage in read_jsonl(config.passages_path)}
    pairs = {}
    messages = selected_messages(config)
    for record in read_jsonl(config.rankings_path):
        if not in_scope(record, config, messages):
            continue
        for entry in record["ranking"][:config.eval_k]:
            key = (record["message_id"], entry["id"])
            if key not in pairs:
                item = items[record["message_id"]]
                pairs[key] = {"dataset": item["source"], "split": item["split"], "message_id": item["id"],
                              "passage_id": entry["id"], "corpus": passages[entry["id"]]["corpus"],
                              "hateful_message": item["hateful_message"], "passage": passages[entry["id"]]["text"]}
    return list(pairs.values())


def selected_messages(config: RelevanceConfig) -> set[str] | None:
    """The first config.messages_per_split retrieved messages of each dataset and split (in the order
    of the sample, the few-shot example messages left out); None = every retrieved message."""
    if config.messages_per_split is None:
        return None
    counts, chosen = {}, set()
    for item in json.loads(config.items_path.read_text(encoding="utf-8"))["items"]:
        key = (item["source"], item["split"])
        if item["id"] not in EXAMPLE_MESSAGE_IDS and counts.get(key, 0) < config.messages_per_split:
            counts[key] = counts.get(key, 0) + 1
            chosen.add(item["id"])
    return chosen


def in_scope(record: dict, config: RelevanceConfig, messages: set[str] | None = None) -> bool:
    """A ranking of the configured datasets, splits, settings (gold only if config.gold; only
    config.settings if given), retrievers and messages (selected_messages), not of a message used as
    a few-shot example of the judge."""
    return (record["message_id"] not in EXAMPLE_MESSAGE_IDS
            and (messages is None or record["message_id"] in messages)
            and record["dataset"] in config.datasets and record["split"] in config.splits
            and record["retriever"] in config.retrievers
            and record["setting"] in settings_for(record["dataset"], config.gold)
            and (config.settings is None or record["setting"].removesuffix(GOLD_SUFFIX) in config.settings))


def prompt_sha256(prompts, input_model) -> str:
    """Fingerprint of the judge prompts (instruction, schema, examples): a judgment made with other
    prompts (e.g. an earlier draft) is not reused, the pair is judged again."""
    text = "\n\n".join(prompt.to_string(input_model(user_input="<message>", context="<passage>")) for prompt in prompts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require_retrieval(config: RelevanceConfig) -> None:
    missing = [path.name for path in (config.items_path, config.passages_path, config.rankings_path) if not path.exists()]
    if missing:
        raise SystemExit(f"Missing in {config.output_dir}: {', '.join(missing)}. Run the retrieve stage first (on the "
                         f"server: sbatch run_context_relevance.sh) and copy data/context_relevance here.")


def request_body(config: RelevanceConfig, prompt: str) -> dict:
    routing = {"require_parameters": True}
    if config.judge_provider:
        routing.update({"order": [config.judge_provider], "allow_fallbacks": False})
    body = {"model": config.judge_model, "messages": [{"role": "user", "content": prompt}],
            "provider": routing, "usage": {"include": True}}
    if config.judge_temperature is not None:
        body["temperature"] = config.judge_temperature
    if config.judge_seed is not None:
        body["seed"] = config.judge_seed
    if config.judge_reasoning_effort:
        body["reasoning"] = {"effort": config.judge_reasoning_effort}
    return body


# finish_reason of an answer declined by the model or the provider: not retried.
REFUSAL_FINISH_REASONS = ("content_filter", "refusal")


def judge_pair(api_key: str, config: RelevanceConfig, prompts, input_model, pair: dict, version: str,
               prompt_id: str | None = None) -> dict:
    from counterspeech_openrouter import complete

    data = input_model(user_input=pair["hateful_message"], context=pair["passage"])
    ratings, responses, usage, providers, finish, status = [], [], [], [], [], "ok"
    for prompt in prompts[:config.judges]:
        rating, answer = None, None
        for _ in range(config.judge_max_retries):
            outcome, response, _seconds = complete(api_key, request_body(config, prompt.to_string(data)))
            if outcome != "ok":  # refused by the provider's moderation
                status, answer = outcome, response.get("error")
                break
            choice = response["choices"][0]
            answer = (choice.get("message") or {}).get("content")
            usage.append(response.get("usage"))
            providers.append(response.get("provider"))
            finish.append(choice.get("finish_reason"))
            rating = parse_rating(answer)
            if rating is not None:
                break
            if choice.get("finish_reason") in REFUSAL_FINISH_REASONS:
                status = "refused"  # declined by the model: the same request would be declined again
                break
        ratings.append(rating)
        responses.append(answer)
    score = ragas_score(*ratings)
    return {key: pair[key] for key in ("dataset", "split", "message_id", "passage_id", "corpus")} | {
        "version": version, "prompt_sha256": prompt_id, "judge_model": config.judge_model, "judges": config.judges,
        "judge1": ratings[0],
        "judge2": ratings[1] if len(ratings) > 1 else None,
        "score": score, "rating_sum": None if None in ratings else sum(ratings),
        "status": status if status != "ok" else ("ok" if None not in ratings else "invalid_rating"),
        "responses": responses, "providers": providers, "finish_reasons": finish,
        "request": {key: value for key, value in request_body(config, "").items() if key != "messages"},
        "cost": sum((u or {}).get("cost") or 0 for u in usage),
        "usage": usage, "judged_at": datetime.now(timezone.utc).isoformat()}


def judged_keys(path, prompt_id: str | None = None) -> set[tuple[str, str]]:
    """The pairs with a valid judgment (made with the prompts prompt_id, if given)."""
    if not path.exists():
        return set()
    return {(r["message_id"], r["passage_id"]) for r in read_jsonl(path)
            if r["status"] == "ok" and (prompt_id is None or r.get("prompt_sha256") == prompt_id)}


def annotated_pairs(config: RelevanceConfig) -> set[tuple[str, str]]:
    """The (message, passage) pairs of the human-annotation workbook (annotation.py)."""
    import csv

    path = config.output_dir / "human_eval" / "context_relevance_annotation_key.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the annotate stage first.")
    with path.open(encoding="utf-8") as stream:
        return {(row["message_id"], row["passage_id"]) for row in csv.DictReader(stream)}


def run_judge(config: RelevanceConfig, versions=DEFAULT_VERSIONS, limit: int | None = None, dry_run: bool = False,
              only_annotated: bool = False, only_previous: bool = False, repeat: bool = False,
              only_judged_by: str | None = None) -> None:
    """only_annotated: judge only the pairs of the human-annotation workbook (e.g. the ragas version,
    to compare it with the custom one against the annotators); only_previous: only the pairs judged
    before with other prompts (e.g. a pilot sample, judged again after a change of the prompts);
    repeat: judge again, with the same prompts, the pairs already judged with them, into
    judgments_<run>_repeat.jsonl (self-consistency of the judge; not used by the metrics);
    only_judged_by: only the pairs another judge model judged with the same prompts (to compare judges)."""
    if not config.judge_model:
        raise ValueError("Choose the judge model (--judge-model, an OpenRouter model id).")
    pairs = pairs_to_judge(config)
    if only_annotated:
        keep = annotated_pairs(config)
        pairs = [pair for pair in pairs if (pair["message_id"], pair["passage_id"]) in keep]
    for version in versions:
        prompts, input_model = judge_prompts(version)
        prompts = prompts[:config.judges]
        path = config.judgments_path(config.judge_model, version)
        prompt_id = prompt_sha256(prompts, input_model)
        done = judged_keys(path, prompt_id)
        pending = [pair for pair in pairs if (pair["message_id"], pair["passage_id"]) not in done]
        if only_judged_by:
            other = judged_keys(config.judgments_path(only_judged_by, version), prompt_id)
            if not other:
                raise FileNotFoundError(f"no {version} judgments of {only_judged_by} with these prompts")
            pending = [pair for pair in pending if (pair["message_id"], pair["passage_id"]) in other]
        if only_previous:
            previous = judged_keys(path)
            pending = [pair for pair in pending if (pair["message_id"], pair["passage_id"]) in previous]
        if repeat:
            first = done
            path = path.with_name(f"{path.stem}_repeat.jsonl")
            done = judged_keys(path, prompt_id)
            pending = [pair for pair in pairs
                       if (key := (pair["message_id"], pair["passage_id"])) in first and key not in done]
        if limit is not None:
            # A random sample (seed 42) of the pending pairs, spread over messages, datasets and
            # splits (reproducible for the same pending pairs).
            order = random.Random(42).sample(range(len(pending)), len(pending))
            pending = [pending[i] for i in sorted(order[:limit])]
        characters = sum(len(prompt.to_string(input_model(user_input=p["hateful_message"], context=p["passage"])))
                         for p in pending for prompt in prompts)
        print(f"[{version}] {len(pairs)} pairs, {len(done)} already judged with these prompts "
              f"({prompt_id[:12]}), {len(pending)} to judge: "
              f"{config.judges * len(pending)} requests, about {characters / 4 / 1e6:.2f}M input tokens (4 characters/token).")
        if dry_run:
            if pending:
                example = pending[0]
                print(f"--- judge 1 prompt ({version}) ---\n"
                      + prompts[0].to_string(input_model(user_input=example["hateful_message"], context=example["passage"])))
            continue
        if not pending:
            continue
        from counterspeech_openrouter import append_record
        from unito_amazon.card_creation.openrouter_generation import load_api_key

        api_key = load_api_key()
        started, cost, failures = time.time(), 0.0, 0
        with ThreadPoolExecutor(max_workers=config.judge_workers) as pool:
            futures = [pool.submit(judge_pair, api_key, config, prompts, input_model, pair, version, prompt_id) for pair in pending]
            for number, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                with _lock:
                    append_record(path, record)
                cost += record["cost"]
                failures += record["status"] != "ok"
                if number % 100 == 0 or number == len(futures):
                    print(f"[{version}] {number}/{len(futures)} pairs, ${cost:.4f}, {failures} not ok, "
                          f"{time.time() - started:.0f}s")
        print(f"[{version}] judgments in {path}")
