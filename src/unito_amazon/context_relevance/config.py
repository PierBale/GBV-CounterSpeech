"""Settings of the context-relevance evaluation of retrieval (chunks vs cards, with and without EDOS label).

Six settings (SETTINGS), each with two dense retrievers (RETRIEVERS: Qwen3-Embedding-8B, BGE-M3),
EDOS label predicted by M7-FE (no gold label unless gold=True); retrieval keeps the top-k_max (10)
passages per hateful message, and every (message, passage) pair in a top-eval_k (5) is judged once
with the custom RAGAS ContextRelevance prompt (one judge by default); CR@k / P@k / nDCG@k are
computed for k = 1..eval_k. Raising eval_k later only judges the pairs that are missing.
Messages: EDOS (sexist, official dev and test splits) and Multi-Target CONAN (target WOMEN, our
20/80 dev/test split, dataset_manager/splits.py); tuning on dev, results on test.
"""

from dataclasses import dataclass, field
from pathlib import Path

from unito_amazon.counterspeech_experiment.config import PROJECT_ROOT, ExperimentConfig

# name -> (corpus, pool, query). corpus: "chunks" (paragraphs of the document base) or "cards"
# (the evidence of the cards); pool: "all" (the whole corpus), "cards" (only the chunks the cards
# were made from), "label" (the cards of the EDOS label, or the chunks they were made from);
# query: "message" (the hateful message) or "label_query" (EDOS category + definition + message).
SETTINGS = {
    "chunks": ("chunks", "all", "message"),
    "card_chunks": ("chunks", "cards", "message"),
    "cards": ("cards", "all", "message"),
    "chunks_label_query": ("chunks", "all", "label_query"),
    "card_chunks_label": ("chunks", "label", "message"),
    "cards_label": ("cards", "label", "message"),
}
LABEL_SETTINGS = ("chunks_label_query", "card_chunks_label", "cards_label")
# On EDOS the label settings also run with the gold label (oracle): <setting>_gold.
GOLD_SUFFIX = "_gold"
SETTING_NAMES = {
    "chunks": "Chunks (all)",
    "card_chunks": "Chunks (cards)",
    "cards": "Cards",
    "chunks_label_query": "Chunks (all) + EDOS query",
    "card_chunks_label": "Chunks (cards) + EDOS filter",
    "cards_label": "Cards + EDOS filter",
}

# Dense retrievers (exact cosine search, no reranking): qwen3 = Qwen3-Embedding-8B with the
# experiment's indexes and query instruction; bge_m3 = BAAI/bge-m3 (no instruction).
RETRIEVERS = ("qwen3", "bge_m3")
RETRIEVER_NAMES = {"qwen3": "Qwen3-Embedding-8B", "bge_m3": "BGE-M3"}
BGE_MODEL = "BAAI/bge-m3"

# custom: the default; ragas: the prompts of ragas as they are (e.g. only on the human-annotated pairs).
JUDGE_VERSIONS = ("ragas", "custom")
DEFAULT_VERSIONS = ("custom",)


def setting_name(setting: str) -> str:
    if setting.endswith(GOLD_SUFFIX):
        return SETTING_NAMES[setting.removesuffix(GOLD_SUFFIX)] + " (gold)"
    return SETTING_NAMES[setting]


def settings_for(dataset: str, gold: bool = True) -> tuple[str, ...]:
    """The settings of a dataset: the gold-label variants need EDOS annotations."""
    extra = tuple(s + GOLD_SUFFIX for s in LABEL_SETTINGS) if gold and dataset == "edos" else ()
    return (*SETTINGS, *extra)


@dataclass(frozen=True)
class RelevanceConfig:
    output_dir: Path = PROJECT_ROOT / "data" / "context_relevance"
    # Corpora, embedding model, query instruction, indexes and M7-FE labels of the experiment.
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    datasets: tuple[str, ...] = ("edos", "multiconan")
    splits: tuple[str, ...] = ("dev", "test")
    # Messages per dataset and split, drawn with the experiment seed (a smaller sample is a prefix
    # of a larger one); None = all (EDOS dev 486, test 970; Multi-Target CONAN dev 112, test 448).
    # Judge / metrics / annotate: the first messages_per_split retrieved messages of each dataset and
    # split (the few-shot example messages left out), so a smaller value evaluates a prefix.
    messages_per_split: int | None = 100
    # Only the M7-FE label; True adds on EDOS the label settings with the gold label (oracle).
    gold: bool = False
    retrievers: tuple[str, ...] = RETRIEVERS
    # Judge / metrics / annotate: only these settings (None = all of SETTINGS).
    settings: tuple[str, ...] | None = None

    k_max: int = 10   # passages kept by retrieval
    eval_k: int = 5   # passages judged and evaluated (k = 1..eval_k)

    # Judge (OpenRouter): Claude Haiku 5.5 served by Anthropic only, reasoning effort low (a 0/1/2
    # rating). temperature / seed are sent only when not None: Claude Haiku 5.5 accepts neither (with
    # require_parameters OpenRouter would find no endpoint); for another model the CLI sends 0 and 42.
    judge_model: str | None = "anthropic/claude-haiku-5.5"
    judge_provider: str | None = "anthropic"
    judge_temperature: float | None = None
    judge_seed: int | None = None
    judge_reasoning_effort: str | None = "low"
    judge_workers: int = 8
    judge_max_retries: int = 5  # as ragas ContextRelevance
    # Judge prompts per pair: 1 (the first ragas prompt) or 2 (both, averaged, as ragas does).
    judges: int = 1

    # Metrics: a passage is relevant for P@k if its mean rating is >= 1 ("partially relevant" or better),
    # i.e. if the sum of the ratings is >= judges; the graded relevance of nDCG is the sum (0..2*judges).

    @property
    def relevant_level(self) -> int:
        return self.judges

    @property
    def items_path(self) -> Path:
        return self.output_dir / "items.json"

    @property
    def passages_path(self) -> Path:
        return self.output_dir / "passages.jsonl"

    @property
    def rankings_path(self) -> Path:
        return self.output_dir / "rankings.jsonl"

    def judge_dir(self, model: str) -> Path:
        """One folder per judge model: judgments_<version>.jsonl, metrics, plots, annotation."""
        return self.output_dir / "judges" / model.replace("/", "__")

    def run_name(self, version: str) -> str:
        return version if self.judges == 1 else f"{version}_{self.judges}judges"

    def judgments_path(self, model: str, version: str) -> Path:
        return self.judge_dir(model) / f"judgments_{self.run_name(version)}.jsonl"
