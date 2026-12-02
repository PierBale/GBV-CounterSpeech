"""Experiment logic with fake retrievers, decoder and judge (no model weights)."""

import dataclasses
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from unito_amazon.counterspeech_experiment import generation, judging
from unito_amazon.counterspeech_experiment.config import V3_STRATEGIES, V4_STRATEGIES, ExperimentConfig
from unito_amazon.counterspeech_experiment.retrieval import ExperimentRetrievers, label_chunk_pools
from unito_amazon.evaluation.prompts import CounterSpeechPairwisePrompt
from unito_amazon.evaluation.schema import PairwiseJudgeResult
from unito_amazon.generation.schema import parse_counter_narrative
from unito_amazon.llm.schema import BatchLLMResponse
from unito_amazon.retrieval.schema import Document, RetrievalResult


def fake_factory(llm):
    """Stand-in for unito_amazon.llm.factory, which needs transformers."""
    module = types.ModuleType("unito_amazon.llm.factory")
    module.LLMFactory = types.SimpleNamespace(create=lambda config: llm)
    return mock.patch.dict(sys.modules, {"unito_amazon.llm.factory": module})


def card(index: int, code: str) -> Document:
    return Document(id=f"card{index}", text=f"evidence {index}", metadata={
        "edos_label_code": code, "edos_label": f"{code} label {code}", "edos_definition": f"definition {code}",
        "chunk_id": f"c{index}"})


def result(document: Document, rank: int) -> RetrievalResult:
    return RetrievalResult(document=document, score=1 - rank / 100, rank=rank, retriever_name="fake")


class FakeRetriever:
    """Fixed ranking; reversed for queries that contain an EDOS category (label in the query)."""

    def __init__(self, documents):
        self.documents = documents
        self.queries = []

    def retrieve(self, query, top_k):
        self.queries.append(query)
        ranking = self.documents[::-1] if query.startswith("Category of gender-based violence") else self.documents
        return [result(document, rank) for rank, document in enumerate(ranking[:top_k], start=1)]


class RetrievalTests(unittest.TestCase):
    def test_label_filter_keeps_the_card_ranking_within_the_label(self):
        retrievers = ExperimentRetrievers.__new__(ExperimentRetrievers)
        retrievers.config = ExperimentConfig()  # top_k 4, hybrid 2 cards + 2 chunks
        retrievers.cards = [card(i, "2.1" if i % 2 else "3.2") for i in range(20)]
        retrievers.card_retriever = FakeRetriever(retrievers.cards)
        retrievers.chunks = [Document(id=f"c{i}", text="chunk") for i in range(25)]
        retrievers.chunk_retriever = FakeRetriever(retrievers.chunks)
        retrievers.label_chunks = label_chunk_pools(retrievers.cards)
        retrievers.definitions = {"2.1": ("descriptive attacks", "definition 2.1"), "3.2": ("stereotypes", "definition 3.2")}
        retrieved = retrievers.retrieve("message", "2.1 descriptive attacks", "3.2 stereotypes")
        ids = {name: [r.document.id for r in results] for name, results in retrieved.items()}
        self.assertEqual(ids["card_rag"], [f"card{i}" for i in range(4)])
        self.assertEqual(ids["card_rag_label"], ["card1", "card3", "card5", "card7"])
        self.assertEqual([r.rank for r in retrieved["card_rag_label"]], [1, 2, 3, 4])
        self.assertEqual(ids["card_rag_gold_label"], ["card0", "card2", "card4", "card6"])
        self.assertEqual(ids["rag"], [f"c{i}" for i in range(4)])
        # RAG + label: the chunks the cards of the label come from, in the chunk ranking.
        self.assertEqual(ids["rag_label"], ["c1", "c3", "c5", "c7"])
        self.assertEqual([r.rank for r in retrieved["rag_label"]], [1, 2, 3, 4])
        self.assertEqual(ids["rag_gold_label"], ["c0", "c2", "c4", "c6"])
        # RAG + label in the query: predicted category, definition and message in one query, over all
        # the chunks (no label filter: c24, c23 belong to no label pool).
        self.assertEqual(retrievers.chunk_retriever.queries[1],
                         "Category of gender-based violence: descriptive attacks. Definition: definition 2.1\n"
                         "Hate speech: message")
        self.assertEqual(ids["rag_label_query"], ["c24", "c23", "c22", "c21"])
        # Hybrid: top 2 cards and top 2 chunks, alternated card first, within the label's pools.
        self.assertEqual(ids["hybrid_rag"], ["card0", "c0", "card1", "c1"])
        self.assertEqual([r.rank for r in retrieved["hybrid_rag"]], [1, 2, 3, 4])
        self.assertEqual(ids["hybrid_rag_label"], ["card1", "c1", "card3", "c3"])
        self.assertEqual(ids["hybrid_rag_gold_label"], ["card0", "c0", "card2", "c2"])
        without_gold = retrievers.retrieve("message", "2.1 descriptive attacks")
        for name in ("card_rag_gold_label", "rag_gold_label", "hybrid_rag_gold_label"):
            self.assertNotIn(name, without_gold)
        with self.assertRaises(ValueError):
            retrievers.retrieve("message", "1.1 threats of harm")


class ParsingAndPromptTests(unittest.TestCase):
    def test_counter_speech_key_and_legacy_key(self):
        self.assertEqual(parse_counter_narrative('{"counter_speech": " Hi. "}'), ("Hi.", True))
        self.assertEqual(parse_counter_narrative('```json\n{"counter_narrative": "Old."}\n```'), ("Old.", True))
        self.assertFalse(parse_counter_narrative('{"answer": "x"}')[1])
        # Repeated closing braces after a complete object (seen in counterspeech_v3).
        self.assertEqual(parse_counter_narrative('{\n  "counter_speech": "Hi there."\n}}}}}}}'), ("Hi there.", True))
        self.assertEqual(parse_counter_narrative('{"counter_speech": "Hi."\n}>>}'), ("Hi.", True))
        self.assertFalse(parse_counter_narrative('{"counter_speech": "unfinished')[1])

    def test_judge_criteria(self):
        social = CounterSpeechPairwisePrompt("social_media").build("hs", "r1", "r2")
        self.assertIn("Friendly and colloquial language is preferred.", social)
        self.assertIn("based on the criteria above", social)
        self.assertNotIn("Number of facts", social)
        self.assertIn("Number of facts", CounterSpeechPairwisePrompt().build("hs", "r1", "r2"))
        with self.assertRaises(ValueError):
            CounterSpeechPairwisePrompt("other")


class FakeLLM:
    tokenizer = None

    def __init__(self):
        self.calls = 0

    def generate_batch(self, prompts, config):
        self.calls += len(prompts)
        return BatchLLMResponse(texts=[json.dumps({"counter_speech": f"reply {i}"}) for i in range(len(prompts))],
                                model_name="fake", provider="fake")

    def destroy(self):
        pass


class GenerationAndJudgeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        # counterspeech_v3 settings: short prompts, hybrid systems included.
        self.config = dataclasses.replace(ExperimentConfig(), output_dir=Path(self.directory.name),
                                          generation_batch_size=3, prompt_style="short", strategies=V3_STRATEGIES,
                                          judge_all_pairs=False, label_in_prompt=True)
        items = [{"id": f"m{i}", "source": "edos" if i < 2 else "multiconan", "split": None, "target": "WOMEN",
                  "hateful_message": f"message {i}", "reference_counter_speech": None,
                  "gold_edos_label": "3.2 immutable gender differences" if i < 2 else None,
                  "predicted_edos_label": "2.1 descriptive attacks", "classifier": {}} for i in range(4)]
        cards = [card(i, "2.1") for i in range(6)] + [card(i, "3.2") for i in range(6, 11)]

        def chunks(first):
            return [result(Document(id=f"c{i}", text=f"chunk {i}"), i - first + 1) for i in range(first, first + 4)]

        retrieved = {"rag": chunks(1), "rag_label": chunks(6), "rag_label_query": chunks(16), "rag_gold_label": chunks(11),
                     "card_rag": [result(c, i) for i, c in enumerate(cards[:4], start=1)],
                     "card_rag_label": [result(c, i) for i, c in enumerate(cards[1:5], start=1)],
                     "card_rag_gold_label": [result(c, i) for i, c in enumerate(cards[6:10], start=1)]}
        for name, label_cards in (("hybrid_rag", cards[:2]), ("hybrid_rag_label", cards[1:3]),
                                  ("hybrid_rag_gold_label", cards[6:8])):
            mixed = [doc for pair in zip(label_cards, [Document(id=f"h{name}{i}", text=f"hchunk {i}") for i in range(2)])
                     for doc in pair]
            retrieved[name] = [result(doc, i) for i, doc in enumerate(mixed, start=1)]
        fake = mock.MagicMock()
        fake.retrieve.return_value = retrieved
        fake.definitions = {"2.1": ("descriptive attacks", "definition 2.1"),
                            "3.2": ("immutable gender differences", "definition 3.2")}
        fake.metadata.return_value = {}
        self.patches = [
            mock.patch.object(generation, "attach_predicted_labels", return_value=items),
            mock.patch.object(generation, "load_or_create_subset", return_value=items),
            mock.patch.object(generation, "ExperimentRetrievers", return_value=fake),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.directory.cleanup()

    def test_v5_prompts(self):
        config = dataclasses.replace(ExperimentConfig(), output_dir=Path(self.directory.name) / "v5",
                                     generation_batch_size=3)  # defaults: counterspeech_v5
        with fake_factory(FakeLLM()):
            generation.run_generation(config)
        records = [json.loads(line) for line in config.generations_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 4 * 5)
        by_strategy = {r["generation_strategy"]: r for r in records if r["id"] == "m0"}
        self.assertEqual(set(by_strategy), {"zero_shot", "rag", "rag_label_query", "card_rag", "card_rag_label"})
        json_part = '\n\nReturn valid JSON only:\n{\n  "counter_speech": "string"\n}'
        head = ("Given the hateful claim provided in HS, generate a two sentence-long counter-speech in English "
                "following the guidelines provided in GUIDELINES.\nGUIDELINES: Avoid abusive language and divisive "
                "labels (e.g., sexist, misogynist). ")
        self.assertEqual(by_strategy["zero_shot"]["system_prompt"], head + "Respond with kindness and respect." + json_part)
        with_evidence = (head + "Challenge the claim, not the person who wrote it. Counter HS with evidence and "
                         "reliable sources. Respond with kindness and respect." + json_part)
        for strategy in ("rag", "rag_label_query", "card_rag", "card_rag_label"):
            self.assertEqual(by_strategy[strategy]["system_prompt"], with_evidence)
        task = ("Respond to the hateful message (HS) below by writing a short counter-speech that is respectful, "
                "persuasive, self-contained, and suitable for social media (maximum 2 sentences).")
        self.assertEqual(by_strategy["zero_shot"]["prompt"], f"{task}\nHS: message 0\n### Counter-speech:")
        tail = (f"\n{task} Ground your response in the EVIDENCE above. Avoid explicitly referring to the evidence.\n"
                "HS: message 0\n### Counter-speech:")
        self.assertEqual(by_strategy["rag"]["prompt"],
                         "EVIDENCE:\n[1] chunk 1\n\n[2] chunk 2\n\n[3] chunk 3\n\n[4] chunk 4" + tail)
        self.assertEqual(by_strategy["card_rag"]["prompt"],
                         "EVIDENCE:\n[1] evidence 0\n\n[2] evidence 1\n\n[3] evidence 2\n\n[4] evidence 3" + tail)
        # The EDOS label only steers retrieval: same prompt as without label, other evidence.
        self.assertEqual(by_strategy["card_rag_label"]["prompt"],
                         "EVIDENCE:\n[1] evidence 1\n\n[2] evidence 2\n\n[3] evidence 3\n\n[4] evidence 4" + tail)
        self.assertEqual(by_strategy["rag_label_query"]["prompt"],
                         "EVIDENCE:\n[1] chunk 16\n\n[2] chunk 17\n\n[3] chunk 18\n\n[4] chunk 19" + tail)
        for strategy in ("card_rag_label", "rag_label_query"):
            self.assertIsNone(by_strategy[strategy]["category_in_prompt"])
            self.assertEqual(by_strategy[strategy]["edos_label_used"], "2.1 descriptive attacks")
        self.assertEqual([e["id"] for e in by_strategy["rag_label_query"]["evidence"]], [f"c{i}" for i in range(16, 20)])
        # With the label in the prompt (OpenRouter + EDOS generation systems): a "GBV:" line after HS.
        prompt = generation.build_prompts(dataclasses.replace(config, label_in_prompt=True))["card_rag_label"]
        results = [RetrievalResult(document=Document(id=f"e{i}", text=f"evidence {i}"), score=1.0, rank=i,
                                   retriever_name="test") for i in range(1, 5)]
        self.assertEqual(prompt.system_prompt, with_evidence)
        self.assertEqual(
            prompt.build("message 0", results, ("descriptive attacks", "definition 2.1")),
            "EVIDENCE:\n[1] evidence 1\n\n[2] evidence 2\n\n[3] evidence 3\n\n[4] evidence 4\n"
            f"{task} Ground your response in the EVIDENCE above and take into account the gender-based violence "
            "category of the HS described in GBV. Avoid explicitly referring to the evidence or naming the category.\n"
            "HS: message 0\nGBV: descriptive attacks: definition 2.1\n### Counter-speech:")

    def test_v4_guidelines_prompts_without_hybrid(self):
        config = dataclasses.replace(ExperimentConfig(), output_dir=Path(self.directory.name) / "v4",
                                     generation_batch_size=3, prompt_style="guidelines",
                                     strategies=V4_STRATEGIES, label_in_prompt=True)  # counterspeech_v4 settings
        with fake_factory(FakeLLM()):
            generation.run_generation(config)
        records = [json.loads(line) for line in config.generations_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 2 * 6 + 2 * 6)
        self.assertFalse(any(r["generation_strategy"].startswith("hybrid_") or "gold" in r["generation_strategy"]
                             for r in records))
        by_strategy = {r["generation_strategy"]: r for r in records if r["id"] == "m0"}

        self.assertEqual(len({r["system_prompt"] for r in by_strategy.values()}), 1)
        system = by_strategy["rag"]["system_prompt"]
        self.assertTrue(system.startswith("Given the hateful claim provided in HS, generate a two sentence-long "
                                          "counter-speech in English following the guidelines"))
        self.assertIn("divisive labels (e.g., sexist, misogynist)", system)
        self.assertIn('"counter_speech"', system)
        self.assertEqual(by_strategy["zero_shot"]["prompt"],
                         "HS: message 0\nBased on the provided HS, generate a two-sentence counter-speech in "
                         "English.\n### Counter-speech:")
        rag = by_strategy["rag"]["prompt"]
        self.assertTrue(rag.startswith("EVIDENCE:\n[1] chunk 1\n\n[2] chunk 2"))
        self.assertIn("[4] chunk 4\nHS: message 0\nBased on the provided HS and EVIDENCE", rag)
        self.assertNotIn("[5]", rag)
        self.assertIn("The EVIDENCE consists of paragraphs that address gender-based violence. You must necessarily "
                      "use", rag)
        self.assertIn("The EVIDENCE consists of summaries that address gender-based violence.",
                      by_strategy["card_rag"]["prompt"])
        card_label = by_strategy["card_rag_label"]["prompt"]
        self.assertTrue(card_label.startswith("EVIDENCE:\nCategory of gender-based violence: descriptive attacks. "
                                              "Definition: definition 2.1\n\n[1] evidence 1"))
        self.assertEqual(card_label.count("Category of gender-based violence:"), 1)
        self.assertIn("a category of gender-based violence and summaries that address that specific category",
                      card_label)
        self.assertIn("a category of gender-based violence and paragraphs that address that specific category",
                      by_strategy["rag_label"]["prompt"])
        self.assertTrue(rag.endswith("Ground your response exclusively in the evidence.\n### Counter-speech:"))
        # RAG + label in the query: same prompt as RAG + label, its own evidence.
        label_query = by_strategy["rag_label_query"]
        self.assertEqual(label_query["prompt"].replace("chunk 1", "chunk 6").split("[1]")[0],
                         by_strategy["rag_label"]["prompt"].split("[1]")[0])
        self.assertEqual([e["id"] for e in label_query["evidence"]], [f"c{i}" for i in range(16, 20)])
        self.assertEqual(label_query["edos_label_used_kind"], "predicted")
        for record in by_strategy.values():
            self.assertTrue(record["prompt"].endswith("\n### Counter-speech:"))
            self.assertEqual(record["generated_counter_speech"][:5], "reply")
        # Every pair of the 6 systems (15), both orders, 4 messages.
        self.assertEqual(len(judging.build_comparisons(records, config.strategies, config.judge_all_pairs)), 4 * 15 * 2)
        judge = mock.MagicMock()
        judge.judge_batch.side_effect = lambda batch: [
            PairwiseJudgeResult(winner="response_1", response_1_score=7, response_2_score=6, raw_response="x")
            for _ in batch]
        with fake_factory(FakeLLM()), mock.patch.object(judging, "LLMJudge", return_value=judge):
            judging.run_judge(config)
        summary = json.loads((config.output_dir / "judge_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["valid_judgments"], 120)
        self.assertTrue(summary["judge_all_pairs"])
        for source in ("edos", "multiconan"):
            self.assertEqual(sum(key.startswith(source + "|") for key in summary["pairs"]), 15)
        for pair in ("zero_shot|rag_label", "rag|rag_label", "rag_label|card_rag", "rag_label|rag_label_query"):
            self.assertEqual(summary["pairs"][f"all|{pair}"]["messages"], 4)

    def test_generation_resumes_and_judge_covers_all_pairs_in_both_orders(self):
        llm = FakeLLM()
        with fake_factory(llm):
            generation.run_generation(self.config)
            generation.run_generation(self.config)  # nothing left to generate
        self.assertEqual(llm.calls, 2 * 10 + 2 * 7)  # gold-label strategies only for EDOS
        records = [json.loads(line) for line in self.config.generations_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 34)
        self.assertEqual({r["generation_strategy"] for r in records if r["source"] == "multiconan"},
                         set(V3_STRATEGIES) - {"rag_gold_label", "card_rag_gold_label", "hybrid_rag_gold_label"})
        self.assertTrue(all(r["response_format_valid"] for r in records))
        self.assertEqual(records[0]["generated_counter_speech"], "reply 0")
        by_strategy = {r["generation_strategy"]: r for r in records if r["id"] == "m0"}

        # Short prompts (Damo et al. 2025): the same JSON-format system prompt for every system.
        self.assertEqual(len({r["system_prompt"] for r in by_strategy.values()}), 1)
        self.assertIn('"counter_speech"', by_strategy["rag"]["system_prompt"])
        zero_shot = by_strategy["zero_shot"]["prompt"]
        self.assertTrue(zero_shot.startswith("Hateful message: message 0\nGenerate a counter-speech"))
        self.assertTrue(zero_shot.endswith("Counter-speech:"))
        self.assertNotIn("Evidence", zero_shot)
        for name in ("rag", "card_rag", "hybrid_rag"):
            prompt = by_strategy[name]["prompt"]
            self.assertTrue(prompt.startswith("Here are four evidence summaries you MUST use"))
            self.assertIn("Evidence 4:", prompt)
            self.assertNotIn("Evidence 5:", prompt)
            self.assertNotIn("category of gender-based violence", prompt)
            self.assertTrue(prompt.endswith("Hateful message: message 0\nCounter-speech:"))
        rag_label = by_strategy["rag_label"]
        self.assertIn("category of gender-based violence: descriptive attacks (definition: definition 2.1)",
                      rag_label["prompt"])
        self.assertEqual([e["id"] for e in rag_label["evidence"]], [f"c{i}" for i in range(6, 10)])
        rag_gold = by_strategy["rag_gold_label"]
        self.assertIn("category of gender-based violence: immutable gender differences", rag_gold["prompt"])
        self.assertEqual(rag_gold["edos_label_used_kind"], "gold")
        self.assertEqual([e["id"] for e in rag_gold["evidence"]], [f"c{i}" for i in range(11, 15)])
        gold = by_strategy["card_rag_gold_label"]
        self.assertIn("category of gender-based violence: immutable gender differences", gold["prompt"])
        self.assertEqual((gold["edos_label_used_kind"], by_strategy["card_rag_label"]["edos_label_used_kind"]),
                         ("gold", "predicted"))
        self.assertEqual([e["id"] for e in gold["evidence"]], [f"card{i}" for i in range(6, 10)])
        hybrid_gold = by_strategy["hybrid_rag_gold_label"]
        self.assertIn("category of gender-based violence: immutable gender differences", hybrid_gold["prompt"])
        self.assertEqual([e["id"] for e in by_strategy["hybrid_rag_label"]["evidence"]][::2], ["card1", "card2"])

        comparisons = judging.build_comparisons(records, V3_STRATEGIES)
        self.assertEqual(len(comparisons), 2 * 19 * 2 + 2 * 12 * 2)  # judged pairs only

        def fake_judgments(batch):
            # Always prefers the first-shown response, except card_rag_label which always wins.
            out = []
            for record in batch:
                if "card_rag_label" in (record["response_1_strategy"], record["response_2_strategy"]):
                    first = record["response_1_strategy"] == "card_rag_label"
                    out.append(PairwiseJudgeResult(winner="response_1" if first else "response_2",
                                                   response_1_score=8 if first else 5,
                                                   response_2_score=5 if first else 8, raw_response="x"))
                else:
                    out.append(PairwiseJudgeResult(winner="response_1", response_1_score=7,
                                                   response_2_score=6, raw_response="x"))
            return out

        judge = mock.MagicMock()
        judge.judge_batch.side_effect = fake_judgments
        with fake_factory(FakeLLM()), \
                mock.patch.object(judging, "LLMJudge", return_value=judge) as judge_class:
            judging.run_judge(self.config)
        self.assertEqual(judge_class.call_args.kwargs["prompt"].criteria, "social_media")
        judgments = [json.loads(line) for line in self.config.judgments_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual({j["judge_criteria"] for j in judgments}, {"social_media"})
        summary = json.loads((self.config.output_dir / "judge_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["judge_criteria"], "social_media")
        self.assertEqual(summary["valid_judgments"], 124)
        self.assertNotIn("multiconan|card_rag|card_rag_gold_label", summary["pairs"])
        self.assertEqual(summary["pairs"]["edos|card_rag_label|card_rag_gold_label"]["messages"], 2)
        position_bias = summary["pairs"]["all|zero_shot|rag"]
        self.assertEqual((position_bias["a_wins"], position_bias["ties"], position_bias["b_wins"]), (0, 4, 0))
        self.assertEqual(position_bias["order_agreement"], 0)
        label = summary["pairs"]["all|card_rag|card_rag_label"]
        self.assertEqual((label["a_wins"], label["b_wins"], label["a_score"]), (0, 4, 0))
        self.assertEqual(label["mean_judgelm_score_difference_a_minus_b"], -3)
        self.assertEqual(summary["pairs"]["edos|card_rag|card_rag_label"]["messages"], 2)
        # The label strategies are compared only with card-RAG / hybrid using the same label.
        self.assertEqual(summary["pairs"]["all|rag_label|card_rag_label"]["messages"], 4)
        self.assertEqual(summary["pairs"]["edos|rag_gold_label|card_rag_gold_label"]["messages"], 2)
        self.assertNotIn("multiconan|rag_gold_label|card_rag_gold_label", summary["pairs"])
        self.assertFalse(any("|rag|rag_label" in key or "zero_shot|rag_label" in key for key in summary["pairs"]))
        self.assertEqual(summary["pairs"]["multiconan|card_rag_label|hybrid_rag_label"]["messages"], 2)
        self.assertNotIn("multiconan|card_rag_gold_label|hybrid_rag_gold_label", summary["pairs"])

        # Judgments made with other criteria are never mixed in the same folder.
        with self.assertRaises(ValueError), fake_factory(FakeLLM()):
            judging.run_judge(dataclasses.replace(self.config, judge_criteria="facts"))


class SubsetExtensionTests(unittest.TestCase):
    def test_a_larger_sample_with_the_same_seed_extends_the_saved_one(self):
        from unito_amazon.counterspeech_experiment.data import extends

        def subset(size, ids):
            return {"sample_size_per_dataset": size, "seed": 42, "edos_split": "test",
                    "items": [{"id": i, "source": i[0]} for i in ids]}

        small = subset(1, ["e1", "m1"])
        self.assertTrue(extends(small, subset(2, ["e1", "e2", "m1", "m2"])))
        self.assertFalse(extends(small, subset(2, ["e2", "e1", "m1", "m2"])))
        self.assertFalse(extends(small, {**subset(2, ["e1", "e2", "m1", "m2"]), "seed": 7}))


class MetricsTests(unittest.TestCase):
    def test_multiconan_responses_are_scored_against_all_references_of_the_message(self):
        from unito_amazon.counterspeech_experiment import metrics

        with tempfile.TemporaryDirectory() as directory:
            config = dataclasses.replace(ExperimentConfig(), output_dir=Path(directory), strategies=V3_STRATEGIES)
            records = [{"id": f"m{i}", "source": source, "generation_strategy": strategy, "generation_model": "g",
                        "hateful_message": f" message {i} ", "generated_counter_speech": f"reply {i} {strategy}"}
                       for i, source in ((0, "multiconan"), (1, "multiconan"), (2, "edos"))
                       for strategy in V3_STRATEGIES if source == "edos" or "gold" not in strategy]
            config.generations_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            references = {"message 0": ["ref a", "ref b"], "message 1": ["ref c"]}
            calls = []

            class FakeMetric:
                def __init__(self, name):
                    self.name = name

                def compute(self, predictions, references, **kwargs):
                    calls.append((self.name, predictions, references, kwargs))
                    return {"rouge": {"rougeL": [0.1, 0.3]}, "bleu": {"bleu": 0.05},
                            "bertscore": {"f1": [0.5, 0.7]}}[self.name]

            fake_metrics = {name: FakeMetric(name) for name in ("rouge", "bleu", "bertscore")}
            with mock.patch.object(metrics, "multiconan_references", return_value=references), \
                    mock.patch.object(metrics, "load_metrics", return_value=fake_metrics):
                metrics.run_metrics(config)
            self.assertEqual(len(calls), 3 * 7)  # one call per metric and system, reference-based on MultiCONAN only
            name, predictions, refs, kwargs = calls[0]
            self.assertEqual((name, predictions), ("rouge", ["reply 0 zero_shot", "reply 1 zero_shot"]))
            self.assertIn(refs[0], ["ref a", "ref b"])  # one reference, drawn at random
            self.assertEqual(refs[1], "ref c")
            self.assertTrue(all(call[2] == refs for call in calls))  # same references for every system
            self.assertTrue(kwargs["use_stemmer"])
            self.assertEqual(calls[1][3]["model_type"], "bert-base-multilingual-cased")
            summary = json.loads((config.output_dir / "metrics_summary.json").read_text(encoding="utf-8"))
            multiconan, edos = summary["datasets"]["multiconan"], summary["datasets"]["edos"]
            self.assertEqual(list(multiconan["strategies"]), [s for s in V3_STRATEGIES if "gold" not in s])
            self.assertEqual(multiconan["strategies"]["zero_shot"],
                             {"rougeL": 0.2, "bleu": 0.05, "bertscore": 0.6, "gen_len": 3.0, "n": 2})
            self.assertEqual((multiconan["messages_with_several_references"],
                              multiconan["mean_available_reference_count"]), (1, 1.5))
            self.assertEqual(list(edos["strategies"]), list(V3_STRATEGIES))
            self.assertEqual(edos["strategies"]["card_rag_gold_label"],
                             {"rougeL": None, "bleu": None, "bertscore": None, "gen_len": 3.0, "n": 1})

            import counterspeech_experiment_tables as tables
            table = tables.metrics_table(summary)
            self.assertIn(r"Card (arg.)-RAG + EDOS (gold) & -- & -- & -- & 3.000 \\", table)
            self.assertIn(r"\textbf{0.200} & \textbf{0.050} & \textbf{0.600} & 3.000 \\", table)


if __name__ == "__main__":
    unittest.main()


class EfficiencyTests(unittest.TestCase):
    def test_efficiency_records_every_system(self):
        from unito_amazon.counterspeech_experiment import efficiency

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = dataclasses.replace(ExperimentConfig(), output_dir=Path(directory.name))  # v5 systems
        items = [{"id": f"m{i}", "source": "edos" if i < 2 else "multiconan", "split": None, "target": "WOMEN",
                  "hateful_message": f"message {i}", "reference_counter_speech": None, "gold_edos_label": None,
                  "predicted_edos_label": "2.1 descriptive attacks", "classifier": {}} for i in range(4)]
        cards = [card(i, "2.1") for i in range(8)]
        chunks = [Document(id=f"c{i}", text=f"chunk {i}") for i in range(8)]
        retrievers = mock.MagicMock()
        retrievers.cards = cards
        retrievers.card_retriever = FakeRetriever(cards)
        retrievers.chunk_retriever = FakeRetriever(chunks)
        retrievers.definitions = {"2.1": ("descriptive attacks", "definition 2.1")}
        retrievers.retrieve.return_value = {
            "rag": [result(d, i) for i, d in enumerate(chunks[:4], start=1)],
            "rag_label_query": [result(d, i) for i, d in enumerate(chunks[4:], start=1)],
            "card_rag": [result(d, i) for i, d in enumerate(cards[:4], start=1)],
            "card_rag_label": [result(d, i) for i, d in enumerate(cards[4:], start=1)]}
        retrievers.metadata.return_value = {"chunk_count": 8, "card_count": 8}

        class TokenLLM(FakeLLM):
            model = types.SimpleNamespace(parameters=lambda: [types.SimpleNamespace(numel=lambda: 10)])

            def generate_batch(self, prompts, config):
                response = super().generate_batch(prompts, config)
                response.metadata = {"input_tokens": [len(p.split()) for p in prompts], "output_tokens": [5] * len(prompts)}
                return response

        llm = TokenLLM()
        with mock.patch.object(efficiency, "build_subset", return_value={"items": items}), \
                mock.patch.object(efficiency, "attach_predicted_labels", return_value=items), \
                mock.patch.object(efficiency, "ExperimentRetrievers", return_value=retrievers), \
                fake_factory(llm):
            efficiency.run_efficiency(config, per_dataset=2, warmup=2)
        out = config.output_dir / "efficiency"
        rows = [json.loads(line) for line in (out / "efficiency.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 4 * 5)
        self.assertEqual(llm.calls, 4 * 5 + 2)  # every request plus the warm-up
        by = {(r["id"], r["system"]): r for r in rows}
        self.assertEqual(by[("m0", "zero_shot")]["retrieval_seconds"], 0.0)
        self.assertEqual(by[("m0", "rag")]["output_tokens"], 5)
        self.assertLess(by[("m0", "zero_shot")]["input_tokens"], by[("m0", "rag")]["input_tokens"])
        # The label query goes to the chunk index; the card systems search the cards.
        self.assertTrue(any(q.startswith("Category of gender-based violence") for q in retrievers.chunk_retriever.queries))
        # The two warm-up requests are the first with retrieval (m0: rag, rag_label_query): chunk index.
        self.assertEqual(len(retrievers.chunk_retriever.queries), 2 + 4 * 2)
        self.assertEqual(len(retrievers.card_retriever.queries), 4 * 2)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(set(summary), {"zero_shot", "rag", "rag_label_query", "card_rag", "card_rag_label"})
        self.assertEqual(summary["rag"]["requests"], 4)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["batch_size"], manifest["generator"]["parameters"]), (1, 10))


class QualityMetricTests(unittest.TestCase):
    def test_repetition_rate_by_hand(self):
        from unito_amazon.counterspeech_experiment.quality import repetition_rate

        # "a b a b": unigrams a, b both repeated (2/2); bigrams ab x2, ba x1 (1/2) -> sqrt(1 * 0.5).
        self.assertAlmostEqual(repetition_rate(["A, b a b."], seed=0, max_n=2), 0.5 ** 0.5)
        # Windows of 2 tokens over "a a b c": [a a] (1 repeated / 1 distinct), [b c] (0 / 2) -> 1/3.
        self.assertAlmostEqual(repetition_rate(["a a b c"], seed=0, window=2, max_n=1), 1 / 3)
        # Fewer tokens than a window: the whole text is one window.
        self.assertAlmostEqual(repetition_rate(["a b c"], seed=0, window=10, max_n=1), 0.0)

    def test_distinct_and_novelty(self):
        from unito_amazon.counterspeech_experiment.quality import distinct_n, novelty_scores

        self.assertAlmostEqual(distinct_n(["a b", "a c"], 1), 3 / 4)
        self.assertAlmostEqual(distinct_n(["a b", "a b"], 2), 1 / 2)  # bigrams within each response only
        self.assertEqual(novelty_scores(["The cat sat.", "the cat sat"], ["the CAT!", "dog"]), [1 - 2 / 3, 1.0])

    def test_factuality_and_premises(self):
        from unito_amazon.counterspeech_experiment.quality import factuality, premises_of, sentences

        self.assertEqual(sentences("First one. Second? Third"), ["First one.", "Second?", "Third"])
        scores = {("p1", "A."): 0.9, ("p2", "A."): 0.2, ("p1", "B."): 0.1, ("p2", "B."): 0.5}
        self.assertAlmostEqual(factuality("A. B.", ["p1", "p2"], scores), (0.9 + 0.5) / 2)
        self.assertIsNone(factuality("A.", [], scores))
        chunk = lambda cid, text: {"text": text, "metadata": {"chunk_id": cid}}
        records = [{"id": "m0", "generation_strategy": "rag", "evidence": [chunk("c1", "P1"), chunk("c2", "P2")]},
                   {"id": "m0", "generation_strategy": "card_rag", "evidence": [chunk("c2", "card from P2"),
                                                                                chunk("c3", "card from P3")]},
                   {"id": "m0", "generation_strategy": "zero_shot", "evidence": []}]
        own, shared = premises_of(records, {"c1": "P1", "c2": "P2", "c3": "P3"})
        self.assertEqual(own[("m0", "card_rag")], ["card from P2", "card from P3"])
        self.assertEqual(own[("m0", "zero_shot")], [])
        self.assertEqual(shared["m0"], ["P1", "P2", "P3"])  # source paragraphs, the same for every system

    def test_run_quality(self):
        from unito_amazon.counterspeech_experiment import quality

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "generations.jsonl"
        ev = lambda cid, text: {"id": cid, "text": text, "metadata": {"chunk_id": cid}}
        rows = [{"id": "m0", "source": "edos", "generation_strategy": s, "status": status,
                 "generated_counter_speech": text, "evidence": evidence}
                for s, status, text, evidence in (
                    ("zero_shot", "ok", "Women are equal. Respect matters.", []),
                    ("rag", "ok", "Women are equal.", [ev("c1", "P1")]),
                    ("card_rag", "moderated", "", [ev("c2", "card")]))]
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        class FakeScorer:
            def __init__(self, **kwargs):
                pass

            def score(self, pairs):
                return {pair: 0.8 if pair[0] == "P1" else 0.3 for pair in pairs}

        with mock.patch.object(quality, "chunk_documents", return_value=[Document(id="c1", text="P1"),
                                                                         Document(id="c2", text="P2")]), \
                mock.patch.object(quality, "multiconan_references", return_value={"hs": ["Women are equal."]}), \
                mock.patch.object(quality, "toxicity_scores", side_effect=lambda texts, device: [0.01] * len(texts)), \
                mock.patch.object(quality, "EntailmentScorer", FakeScorer):
            quality.run_quality(ExperimentConfig(), path)
        summary = json.loads((path.parent / "quality_summary.json").read_text(encoding="utf-8"))["datasets"]["edos"]
        self.assertEqual(set(summary), {"zero_shot", "rag"})  # the moderated request is left out
        self.assertIsNone(summary["zero_shot"]["fsc_own"])
        self.assertEqual(summary["zero_shot"]["fsc_shared"], 0.8)  # shared premises: P1 only (ok records)
        self.assertEqual(summary["rag"]["fsc_own"], 0.8)
        self.assertEqual(summary["rag"]["novelty"], 0.0)  # identical to a corpus text
        self.assertEqual(summary["rag"]["toxicity"], 0.01)

    def test_run_quality_own_fsc_only(self):
        from unito_amazon.counterspeech_experiment import quality

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "generations.jsonl"
        path.write_text(json.dumps({"id": "m0", "source": "edos", "generation_strategy": "rag",
                                    "generated_counter_speech": "Women are equal.",
                                    "evidence": [{"id": "c1", "text": "P1", "metadata": {"chunk_id": "c1"}}]}),
                        encoding="utf-8")
        seen = []

        class FakeScorer:
            def __init__(self, **kwargs):
                pass

            def score(self, pairs):
                seen.extend(pairs)
                return {pair: 0.5 for pair in pairs}

        with mock.patch.object(quality, "chunk_documents", return_value=[Document(id="c1", text="P1 with titles")]), \
                mock.patch.object(quality, "multiconan_references", return_value={"hs": ["x"]}), \
                mock.patch.object(quality, "toxicity_scores", side_effect=lambda texts, device: [0.0] * len(texts)), \
                mock.patch.object(quality, "EntailmentScorer", FakeScorer):
            quality.run_quality(ExperimentConfig(), path, fsc=("own",))
        self.assertEqual(seen, [("P1", "Women are equal.")])  # no shared paragraph scored
        summary = json.loads((path.parent / "quality_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["datasets"]["edos"]["rag"]["fsc_own"], 0.5)
        self.assertIsNone(summary["datasets"]["edos"]["rag"]["fsc_shared"])
        self.assertEqual(summary["settings"]["fsc_versions"], ["own"])

    def test_run_quality_reference_metrics_and_table(self):
        import counterspeech_experiment_tables as tables
        from unito_amazon.counterspeech_experiment import quality

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "generations.jsonl"
        rows = [{"id": f"{src}-{i}", "source": src, "generation_strategy": system, "hateful_message": f"hs {i} ",
                 "generated_counter_speech": "Women are equal.", "generation_model": "qwen/qwen3",
                 "evidence": [{"id": "c1", "text": "P1", "metadata": {"chunk_id": "c1"}}]}
                for src in ("edos", "multiconan") for system in ("rag", "card_rag") for i in range(2)]
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        calls = []

        def fake_reference_scores(predictions, references, device, loaded):
            calls.append(references)
            return {"per_response": [{"rouge1": 0.5, "rouge2": 0.2, "rougeL": 0.4, "bertscore": 0.8}] * len(predictions),
                    "meteor": 0.3}

        class FakeScorer:
            def __init__(self, **kwargs):
                pass

            def score(self, pairs):
                return {pair: 0.5 for pair in pairs}

        with mock.patch.object(quality, "chunk_documents", return_value=[Document(id="c1", text="P1")]), \
                mock.patch.object(quality, "multiconan_references",
                                  return_value={"hs 0": ["ref 0"], "hs 1": ["ref 1a", "ref 1b"]}), \
                mock.patch.object(quality, "toxicity_scores", side_effect=lambda texts, device: [0.0] * len(texts)), \
                mock.patch.object(quality, "EntailmentScorer", FakeScorer), \
                mock.patch.object(quality, "reference_scores", side_effect=fake_reference_scores):
            quality.run_quality(ExperimentConfig(), path, fsc=("own",))
        self.assertEqual(len(calls), 2)  # Multi-Target CONAN only, once per system
        self.assertEqual(calls[0], calls[1])  # the same references for every system
        self.assertEqual(calls[0][0], "ref 0")
        summary = json.loads((path.parent / "quality_summary.json").read_text(encoding="utf-8"))["datasets"]
        self.assertEqual((summary["multiconan"]["rag"]["rouge2"], summary["multiconan"]["rag"]["meteor"]), (0.2, 0.3))
        self.assertIsNone(summary["edos"]["rag"]["rouge1"])
        records = [json.loads(line) for line in (path.parent / "quality_records.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual({r["bertscore"] for r in records if r["source"] == "multiconan"}, {0.8})
        tables.write_quality_table(path.parent / "quality_summary.json")
        table = (path.parent / "quality.tex").read_text(encoding="utf-8")
        self.assertIn("qwen/qwen3", table)
        self.assertIn(r"R-1$\uparrow$", table)
        self.assertNotIn("shared", table.split(r"\toprule")[1])  # FSc shared not computed: no column
        self.assertIn(r"RAG & -- & -- & -- & -- & --", table)  # EDOS: no references
        self.assertIn(r"Card-RAG & \textbf{0.500}", table)
