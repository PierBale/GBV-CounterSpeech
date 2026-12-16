"""Reference-free quality metrics of the counter-speech, as in FIRE (Nath et al., EMNLP 2026, §5.2),
per dataset and system, for any generations.jsonl (the experiment's, or an OpenRouter model's):

  repetition_rate  ↓ Repetition Rate (Cettolo et al., 2014; corpus-level, as in Tekiroğlu et al., 2020):
                     RR = (prod_{n=1..4} sum_S (V(n,S) - V1(n,S)) / sum_S V(n,S))^(1/4), with V(n,S) the
                     distinct n-grams of window S and V1(n,S) those seen once; windows of 1000 tokens
                     of the responses concatenated (non-overlapping; the last, partial one dropped
                     unless it is the only one). Mean over 5 random orders of the responses.
                     No maintained implementation exists: written from the paper's definition.
  distinct_1/2     ↑ Diversity: distinct n-grams / n-grams of all the responses (Li et al., 2016);
                     distinct_1 is FIRE's "ratio of unique to total tokens".
  novelty          ↑ Novelty (Wang and Wan, 2018) as in the COLING 2025 MCG shared task
                     (hitz-zentroa/eval-MCG-COLING-2025, evaluation/scripts/traditional_metrics.py,
                     Apache-2.0): 1 - max Jaccard similarity of the word sets with the texts of a
                     corpus, mean over the responses; here the corpus is every Multi-Target CONAN
                     counter-narrative for target WOMEN (the generators were not trained on it).
  toxicity         ↓ Detoxify (Hanu and Unitary team, 2020), model "unbiased": mean toxicity.
  fsc_own / fsc_shared  ↑ Factuality Score: NLI entailment (facebook/bart-large-mnli) of each
                     sentence of the response by its best premise, mean over the sentences:
                       own     premises = the evidence given to the system (none for zero-shot);
                       shared  premises = the source paragraphs of every system's evidence for that
                               message (the chunks themselves, or those the cards were made from),
                               the same for all the systems, zero-shot included.
                     Premises are scored one at a time (several exceed the 1024 tokens of BART).

Reference-based, only where references exist (Multi-Target CONAN), with Hugging Face evaluate and one
reference per message as in the metrics stage (drawn at random, seeded, when there are several):
  rouge1 / rouge2 / rougeL  ↑ "rouge", use_stemmer=True, mean of the per-response F1
  bertscore                 ↑ mean F1 of "bertscore", bert-base-multilingual-cased (as the MCG shared task)
  meteor                    ↑ "meteor" with default settings (mean over the responses)

Text normalization for RR, distinct-n and novelty: that of the shared-task script (punctuation
removed, lowercase, whitespace tokens). Writes next to the generations quality_summary.json (per
dataset and system) and quality_records.jsonl (per response: toxicity, novelty, FSc, ROUGE, BERTScore).
"""

import random
import re
import string
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from unito_amazon.card_creation.io import read_jsonl, write_json, write_jsonl

from .config import ExperimentConfig
from .metrics import BERTSCORE_MODEL, multiconan_references, pick_reference
from .retrieval import chunk_documents

NLI_MODEL = "facebook/bart-large-mnli"
TOXICITY_MODEL = "unbiased"
RR_WINDOW, RR_MAX_N, RR_SHUFFLES = 1000, 4, 5
PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize(text: str) -> str:
    """read_txt of the shared-task script."""
    return " ".join(str(text).translate(PUNCTUATION).lower().split())


def ngrams(tokens: list[str], n: int) -> list[tuple]:
    return list(zip(*(tokens[i:] for i in range(n))))


def repetition_rate(texts: list[str], seed: int, window: int = RR_WINDOW, max_n: int = RR_MAX_N,
                    shuffles: int = RR_SHUFFLES) -> float | None:
    rng = random.Random(seed)
    values = []
    for _ in range(shuffles):
        order = list(texts)
        rng.shuffle(order)
        stream = [token for text in order for token in normalize(text).split()]
        if not stream:
            return None
        windows = [stream[i:i + window] for i in range(0, len(stream) - window + 1, window)] or [stream]
        product = 1.0
        for n in range(1, max_n + 1):
            repeated = distinct = 0
            for tokens in windows:
                counts = Counter(ngrams(tokens, n))
                distinct += len(counts)
                repeated += sum(count > 1 for count in counts.values())
            product *= repeated / distinct if distinct else 0.0
        values.append(product ** (1 / max_n))
    return fmean(values)


def distinct_n(texts: list[str], n: int) -> float | None:
    grams = [gram for text in texts for gram in ngrams(normalize(text).split(), n)]
    return len(set(grams)) / len(grams) if grams else None


def jaccard_similarity(a: set, b: set) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def novelty_scores(corpus: list[str], texts: list[str]) -> list[float]:
    """1 - max Jaccard similarity with the corpus, per text (novelty() of the shared-task script)."""
    corpus_sets = [set(text.split()) for text in {normalize(text) for text in corpus}]
    return [1 - max(jaccard_similarity(set(normalize(text).split()), other) for other in corpus_sets)
            for text in texts]


def sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


class EntailmentScorer:
    """P(entailment | premise, hypothesis) with an MNLI model; repeated pairs are scored once."""

    def __init__(self, model_name: str = NLI_MODEL, device: str | None = None, batch_size: int = 8):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {label.lower(): index for label, index in self.model.config.label2id.items()}
        self.entailment = labels["entailment"]
        self.batch_size = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
        # Sorted by length: batches of similar lengths, little padding (memory and time).
        unique = sorted(dict.fromkeys(pairs), key=lambda pair: len(pair[0]) + len(pair[1]))
        scores = {}
        for start in range(0, len(unique), self.batch_size):
            if start and start % (self.batch_size * 250) == 0:
                print(f"NLI: {start}/{len(unique)} pairs")
            batch = unique[start:start + self.batch_size]
            inputs = self.tokenizer([p for p, _ in batch], [h for _, h in batch], return_tensors="pt",
                                    padding=True, truncation="only_first", max_length=1024).to(self.device)
            with self.torch.no_grad():
                probabilities = self.model(**inputs).logits.softmax(dim=-1)[:, self.entailment].tolist()
            scores.update(zip(batch, probabilities))
        return scores


def factuality(text: str, premises: list[str], scores: dict) -> float | None:
    """Mean over the sentences of the best entailment by one premise (None: no premise or no text)."""
    hypotheses = sentences(text)
    if not premises or not hypotheses:
        return None
    return fmean(max(scores[(premise, hypothesis)] for premise in premises) for hypothesis in hypotheses)


def premises_of(records: list[dict], chunk_text: dict[str, str]) -> tuple[dict, dict]:
    """own: (id, system) -> evidence texts; shared: message id -> its source paragraphs (union over
    the systems, in first-seen order)."""
    own, shared = {}, defaultdict(dict)
    for record in records:
        evidence = record.get("evidence") or []
        own[(record["id"], record["generation_strategy"])] = [item["text"] for item in evidence]
        for item in evidence:
            chunk_id = item["metadata"]["chunk_id"]
            if chunk_id not in chunk_text:
                raise ValueError(f"{record['id']}: source chunk {chunk_id} not in the chunks file.")
            shared[record["id"]].setdefault(chunk_id, chunk_text[chunk_id])
    return own, {message: list(texts.values()) for message, texts in shared.items()}


def toxicity_scores(texts: list[str], device: str | None, batch_size: int = 64) -> list[float]:
    from detoxify import Detoxify

    model = Detoxify(TOXICITY_MODEL, device=device or "cpu")
    values = []
    for start in range(0, len(texts), batch_size):
        values += [float(v) for v in model.predict(texts[start:start + batch_size])["toxicity"]]
    return values


REFERENCE_FIELDS = ("rouge1", "rouge2", "rougeL", "bertscore", "meteor")


def reference_scores(predictions: list[str], references: list[str], device: str | None, loaded: dict) -> dict:
    """Per-response ROUGE-1/2/L and BERTScore F1, and the METEOR of the group (evaluate returns its mean)."""
    import evaluate

    for name in ("rouge", "bertscore", "meteor"):
        loaded.setdefault(name, evaluate.load(name))
    rouge = loaded["rouge"].compute(predictions=predictions, references=references, use_stemmer=True,
                                    use_aggregator=False)
    bertscore = loaded["bertscore"].compute(predictions=predictions, references=references,
                                            model_type=BERTSCORE_MODEL, device=device)["f1"]
    return {"per_response": [{"rouge1": r1, "rouge2": r2, "rougeL": rl, "bertscore": bs} for r1, r2, rl, bs
                             in zip(rouge["rouge1"], rouge["rouge2"], rouge["rougeL"], bertscore)],
            "meteor": loaded["meteor"].compute(predictions=predictions, references=references)["meteor"]}


def rounded(value):
    return None if value is None else round(value, 4)


def mean_of(values) -> float | None:
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def run_quality(config: ExperimentConfig, generations_path: Path | None = None,
                fsc: tuple[str, ...] = ("own", "shared")) -> None:
    """fsc: the Factuality Score versions to compute (the others are None)."""
    path = generations_path or config.generations_path
    out = path.parent
    if path.suffix == ".csv":  # counterspeech ablation (ablation.py): evidence ids -> texts
        from .ablation import read_generations

        records = read_generations(path)
    else:
        records = [r for r in read_jsonl(path) if r.get("status", "ok") == "ok"]
    texts = [r["generated_counter_speech"] or "" for r in records]
    chunk_text = {document.id: document.text for document in chunk_documents(config)}
    own, shared = premises_of(records, chunk_text)

    references = multiconan_references()
    corpus = [text for refs in references.values() for text in refs]
    novelty = novelty_scores(corpus, texts)
    import torch

    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    toxicity = toxicity_scores(texts, device)

    def premises(record: dict, version: str) -> list[str]:
        if version == "own":
            return own[(record["id"], record["generation_strategy"])]
        return shared.get(record["id"], [])

    pairs = [(premise, hypothesis) for record, text in zip(records, texts) for hypothesis in sentences(text)
             for premise in {p for version in fsc for p in premises(record, version)}]
    print(f"NLI pairs: {len(set(pairs))}")
    scores = {}
    if pairs:  # fsc=(): no Factuality Score, the NLI model is not even loaded
        scorer = EntailmentScorer(device=device)
        scores = scorer.score(pairs)
        del scorer  # free the GPU for BERTScore
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = []
    for record, text, nov, tox in zip(records, texts, novelty, toxicity):
        rows.append({"id": record["id"], "source": record["source"], "system": record["generation_strategy"],
                     "toxicity": tox, "novelty": nov,
                     **{f"fsc_{version}": factuality(text, premises(record, version), scores)
                        if version in fsc else None for version in ("own", "shared")},
                     "shared_premises": len(shared.get(record["id"], [])),
                     **{field: None for field in REFERENCE_FIELDS if field != "meteor"}})

    by_group = defaultdict(list)
    for record, text, row in zip(records, texts, rows):
        by_group[(record["source"], record["generation_strategy"])].append((record, text, row))
    datasets = defaultdict(dict)
    loaded = {}
    for (source, system), items in sorted(by_group.items()):
        group_texts = [text for _, text, _ in items]
        meteor = None
        if source == "multiconan":  # references: Multi-Target CONAN only
            labels = []
            for record, _, _ in items:
                message = record["hateful_message"].strip()
                if not (refs := references.get(message)):
                    raise ValueError(f"No Multi-Target CONAN reference for {record['id']}.")
                labels.append(pick_reference(refs, message, config.sample_seed))
            scored = reference_scores(group_texts, labels, device, loaded)
            for (_, _, row), values in zip(items, scored["per_response"]):
                row.update(values)
            meteor = scored["meteor"]
        datasets[source][system] = {
            "n": len(items),
            "repetition_rate": rounded(repetition_rate(group_texts, seed=config.sample_seed)),
            "distinct_1": rounded(distinct_n(group_texts, 1)),
            "distinct_2": rounded(distinct_n(group_texts, 2)),
            **{key: rounded(mean_of(row[key] for _, _, row in items))
               for key in ("novelty", "toxicity", "fsc_own", "fsc_shared", "rouge1", "rouge2", "rougeL", "bertscore")},
            "meteor": rounded(meteor),
        }
        print(f"{source} {system}: {datasets[source][system]}")
    write_jsonl(out / "quality_records.jsonl", rows)
    write_json(out / "quality_summary.json", {
        "generated_at": datetime.now(timezone.utc).isoformat(), "generations": str(path),
        "settings": {"repetition_rate": {"window": RR_WINDOW, "max_n": RR_MAX_N, "shuffles": RR_SHUFFLES,
                                         "seed": config.sample_seed},
                     "novelty_corpus": f"Multi-Target CONAN WOMEN counter-narratives ({len(set(map(normalize, corpus)))} distinct)",
                     "toxicity": f"Detoxify {TOXICITY_MODEL}", "nli_model": NLI_MODEL, "fsc_versions": list(fsc),
                     "normalization": "punctuation removed, lowercase, whitespace tokens (MCG shared task)",
                     "references": "Multi-Target CONAN only: one per message, drawn at random (seed "
                                   f"{config.sample_seed}) when there are several",
                     "bertscore_model": BERTSCORE_MODEL, "rouge": "use_stemmer=True, mean F1",
                     "meteor": "evaluate default (alpha 0.9, beta 3, gamma 0.5)"},
        "datasets": datasets,
    })
    print(f"Quality metrics written to {out / 'quality_summary.json'}")
