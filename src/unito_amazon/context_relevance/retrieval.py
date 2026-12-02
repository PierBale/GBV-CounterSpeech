"""Rankings of the context-relevance settings (GPU: Qwen3-Embedding-8B and BGE-M3).

For every message, setting and retriever the top-k_max passages of the setting's pool, by exact
cosine similarity (normalized embeddings, FAISS IndexFlatIP) over the whole corpus, then restricted
to the pool (as the label strategies of the experiment):
  qwen3   the experiment's dense retrieval: Qwen3-Embedding-8B, query instruction CARD_INSTRUCTION,
          the experiment's FAISS indexes;
  bge_m3  BAAI/bge-m3 over the same passage texts, no query instruction (as BGE-M3 expects), its
          own FAISS indexes (built on first use next to the experiment's ones).
The retrievers run one after the other, so only one embedding model is on the GPU at a time.
Pools: chunks = the chunks of the document base; card_chunks = the chunks the cards were made
from; cards = the evidence of the cards; *_label = the cards of the EDOS label predicted by M7-FE
(with config.gold, on EDOS also the gold label), or the chunks they were made from. The query is
the hateful message, or (chunks_label_query) the EDOS category with its definition and the message.
Passage texts are those the generator sees: chunk = section titles + body, card = evidence.

Writes items.json (messages with labels), passages.jsonl (every retrieved passage),
rankings.jsonl (one record per message, setting and retriever) and retrieval_manifest.json.
"""

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone

from unito_amazon.card_creation.io import file_sha256, write_json, write_jsonl
from unito_amazon.card_creation.vector_store import CARD_INSTRUCTION
from unito_amazon.counterspeech_experiment.data import attach_predicted_labels, label_code
from unito_amazon.counterspeech_experiment.retrieval import ExperimentRetrievers, label_query
from unito_amazon.dataset_manager.loader import DatasetLoader
from unito_amazon.dataset_manager.sampling import sample_messages

from .config import BGE_MODEL, GOLD_SUFFIX, RETRIEVERS, SETTINGS, RelevanceConfig, settings_for

BGE_INDEXES = {"chunks": "chunks_bge-m3.faiss", "cards": "cards_evidence_bge-m3.faiss"}


def _optional(value):
    return None if value is None or value != value else value  # NaN -> None


def build_items(config: RelevanceConfig) -> list[dict]:
    """The messages of every dataset and split, with the M7-FE label (and the gold one on EDOS)."""
    items = []
    for dataset in config.datasets:
        for split in config.splits:
            frame = DatasetLoader.load_dataset(dataset, split=split, targets=["WOMEN"])
            if dataset == "edos":
                frame = frame[frame["label_sexist"] == "sexist"]
            available = frame["hate_speech"].astype(str).str.strip().nunique()
            size = available if config.messages_per_split is None else config.messages_per_split
            if size > available:
                raise ValueError(f"Only {available} unique messages in {dataset} {split}, {size} requested.")
            frame = sample_messages(frame, size, config.experiment.sample_seed)
            for _, row in frame.iterrows():
                items.append({"id": row["id"], "source": dataset, "split": split,
                              "hateful_message": row["hate_speech"],
                              "gold_edos_label": _optional(row["edos_label"])})
            print(f"{dataset} {split}: {len(frame)} messages (of {available}).")
    return attach_predicted_labels(items, config.experiment)


class SettingRetrievers:
    """Dense rankings over the whole corpora (cached per query), restricted to the pools.

    open(retriever) loads one embedding model with its indexes, close(retriever) releases it.
    Tests pass `engines` (retriever -> corpus -> object with retrieve(query, top_k)) instead.
    """

    def __init__(self, config: RelevanceConfig, base=None, engines: dict | None = None):
        self.config = config
        self.base = base or ExperimentRetrievers(config.experiment)
        self.documents = {"chunks": self.base.chunks, "cards": self.base.cards}
        self.card_chunk_ids = set().union(*self.base.label_chunks.values())
        self._injected = engines
        self.engines = {}
        self._cache = {}

    def open(self, retriever: str) -> None:
        if retriever not in RETRIEVERS:
            raise ValueError(f"Unknown retriever {retriever!r}; choose from {RETRIEVERS}.")
        if self._injected is not None:
            self.engines[retriever] = self._injected[retriever]
        elif retriever == "qwen3":
            self.base.load()
            self.engines[retriever] = {"chunks": self.base.chunk_retriever, "cards": self.base.card_retriever}
        else:
            from unito_amazon.card_creation.vector_store import FaissEvidenceRetriever

            experiment = self.config.experiment
            options = dict(model_name=BGE_MODEL, batch_size=experiment.embedding_batch_size,
                           max_tokens=experiment.embedding_max_tokens, device=experiment.device)
            engines = {corpus: FaissEvidenceRetriever(retriever_name=f"bge_m3_{corpus}", **options)
                       for corpus in self.documents}
            # One encoder for both indexes and the queries: the weights are loaded once.
            engines["cards"].encoder = engines["chunks"]._encoder()
            engines["cards"].max_tokens = engines["chunks"].max_tokens
            for corpus, engine in engines.items():
                engine.load_or_index(self.documents[corpus], experiment.index_dir / BGE_INDEXES[corpus])
            self.engines[retriever] = engines

    def close(self, retriever: str) -> None:
        engines = self.engines.pop(retriever)
        if self._injected is not None:
            return
        if retriever == "qwen3":
            self.base.close()
        else:
            engines["cards"].encoder = None
            engines["chunks"].close()

    def pool(self, corpus: str, pool: str, label: str | None) -> set[str] | None:
        if pool == "all":
            return None
        if pool == "cards":
            return self.card_chunk_ids if corpus == "chunks" else None
        code = label_code(label)
        if corpus == "chunks":
            return self.base.label_chunks[code]
        return {card.id for card in self.base.cards if card.metadata["edos_label_code"] == code}

    def query(self, kind: str, message: str, label: str | None) -> str:
        if kind == "message":
            return message
        return label_query(self.base.definitions[label_code(label)], message)

    def ranking(self, retriever: str, corpus: str, query: str) -> list[tuple[str, float]]:
        key = (retriever, corpus, query)
        if key not in self._cache:
            results = self.engines[retriever][corpus].retrieve(query, top_k=len(self.documents[corpus]))
            self._cache[key] = [(result.document.id, float(result.score)) for result in results]
        return self._cache[key]


def setting_label(setting: str, item: dict) -> str | None:
    if setting.endswith(GOLD_SUFFIX):
        return item["gold_edos_label"]
    base = setting.removesuffix(GOLD_SUFFIX)
    return item["predicted_edos_label"] if SETTINGS[base][1] == "label" or SETTINGS[base][2] == "label_query" else None


def run_retrieval(config: RelevanceConfig, retrievers: SettingRetrievers | None = None) -> None:
    items = build_items(config)
    retrievers = retrievers or SettingRetrievers(config)

    # Query and pool of every message and setting.
    specs, pool_sizes = [], defaultdict(set)
    for item in items:
        for setting in settings_for(item["source"], config.gold):
            corpus, pool_kind, query_kind = SETTINGS[setting.removesuffix(GOLD_SUFFIX)]
            label = setting_label(setting, item)
            query = retrievers.query(query_kind, item["hateful_message"], label)
            pool = retrievers.pool(corpus, pool_kind, label)
            size = len(retrievers.documents[corpus]) if pool is None else len(pool)
            pool_sizes[setting].add(size)
            specs.append(({"dataset": item["source"], "split": item["split"], "message_id": item["id"],
                           "setting": setting, "corpus": corpus, "label": label, "query": query,
                           "pool_size": size}, pool))

    # One retriever at a time (one embedding model on the GPU).
    rankings = []
    for retriever in config.retrievers:
        retrievers.open(retriever)
        for number, (base, pool) in enumerate(specs, start=1):
            ranked = [(doc, score) for doc, score in retrievers.ranking(retriever, base["corpus"], base["query"])
                      if pool is None or doc in pool]
            rankings.append({**base, "retriever": retriever, "ranking": _ranking(ranked[:config.k_max])})
            if number % 500 == 0 or number == len(specs):
                print(f"{retriever}: {number}/{len(specs)} rankings.")
        retrievers.close(retriever)

    order = list(config.retrievers)
    rankings.sort(key=lambda r: (r["dataset"], r["split"], r["message_id"], r["setting"], order.index(r["retriever"])))
    retrieved = {entry["id"] for record in rankings for entry in record["ranking"]}
    passages = [{"id": doc.id, "corpus": corpus, "text": doc.text,
                 **{key: doc.metadata.get(key) for key in ("chunk_id", "card_id", "source_file", "edos_label")
                    if doc.metadata.get(key) is not None}}
                for corpus, documents in retrievers.documents.items() for doc in documents if doc.id in retrieved]

    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.items_path, {"seed": config.experiment.sample_seed,
                                   "messages_per_split": config.messages_per_split, "items": items})
    write_jsonl(config.passages_path, passages)
    write_jsonl(config.rankings_path, rankings)
    experiment = config.experiment
    specs_of = {"qwen3": {"model": experiment.embedding_model, "query_instruction": CARD_INSTRUCTION,
                          "indexes": ["chunks_qwen3-embedding-8b.faiss", "cards_evidence_qwen3-embedding-8b.faiss"]},
                "bge_m3": {"model": BGE_MODEL, "query_instruction": None, "indexes": list(BGE_INDEXES.values())}}
    write_json(config.output_dir / "retrieval_manifest.json", {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "settings": {name: dict(zip(("corpus", "pool", "query"), spec)) for name, spec in SETTINGS.items()},
        "gold_label_settings_on_edos": config.gold,
        "retrievers": {name: specs_of[name] for name in config.retrievers},
        "similarity": "cosine (normalized embeddings, FAISS IndexFlatIP, exact search)",
        "pools": "whole corpus ranked, then restricted to the pool of the setting",
        "index_dir": str(experiment.index_dir),
        "k_max": config.k_max,
        "pool_sizes": {setting: sorted(sizes) for setting, sizes in pool_sizes.items()},
        "messages": {f"{d}/{s}": sum(i["source"] == d and i["split"] == s for i in items)
                     for d in config.datasets for s in config.splits},
        "chunks_path": str(experiment.chunks_path), "chunks_sha256": file_sha256(experiment.chunks_path),
        "cards_path": str(experiment.cards_path), "cards_sha256": file_sha256(experiment.cards_path),
        "config": {key: str(value) if not isinstance(value, (int, float, bool, type(None), tuple)) else value
                   for key, value in asdict(config).items() if key != "experiment"},
        "rankings": len(rankings), "passages": len(passages),
    })
    print(f"{len(rankings)} rankings and {len(passages)} passages written to {config.output_dir}")


def _ranking(ranked: list[tuple[str, float]]) -> list[dict]:
    return [{"id": doc, "score": score, "rank": rank} for rank, (doc, score) in enumerate(ranked, start=1)]
