"""Context-relevance pipeline with fake retrievers and judge (no model weights, no API)."""

import csv
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from unito_amazon.card_creation.io import read_jsonl
from unito_amazon.context_relevance import annotation, judge, metrics, retrieval
from unito_amazon.context_relevance.config import RelevanceConfig, settings_for
from unito_amazon.retrieval.schema import Document, RetrievalResult

LABELS = {"1.1": "1.1 threats of harm", "2.1": "2.1 descriptive attacks"}


class FakeDense:
    """Ranks by the number of query words in the document, then by id (descending if reverse)."""

    def __init__(self, documents, reverse=False):
        self.documents, self.reverse = documents, reverse

    def retrieve(self, query, top_k):
        words = set(query.lower().split())
        overlap = lambda d: len(words & set(d.text.lower().split()))
        ranked = sorted(self.documents, key=lambda d: d.id, reverse=self.reverse)
        ranked = sorted(ranked, key=lambda d: -overlap(d))
        return [RetrievalResult(document=d, score=float(len(words & set(d.text.lower().split()))), rank=r,
                                retriever_name="fake") for r, d in enumerate(ranked[:top_k], start=1)]


class FakeBase:
    def __init__(self):
        self.chunks = [Document(id=f"c{i}", text=f"chunk {i} women work {'violence ' * (i % 3)}",
                                metadata={"chunk_id": f"c{i}"}) for i in range(1, 13)]
        # Cards 1-4 of label 1.1 (from chunks 1-4), cards 5-8 of label 2.1 (from chunks 5-8).
        self.cards = [Document(id=f"k{i}", text=f"card {i} evidence women {'harm ' * (i % 2)}",
                               metadata={"card_id": f"k{i}", "chunk_id": f"c{i}",
                                         "edos_label_code": "1.1" if i <= 4 else "2.1",
                                         "edos_label": LABELS["1.1" if i <= 4 else "2.1"]}) for i in range(1, 9)]
        self.label_chunks = {"1.1": {"c1", "c2", "c3", "c4"}, "2.1": {"c5", "c6", "c7", "c8"}}
        self.definitions = {"1.1": ("threats of harm", "def one"), "2.1": ("descriptive attacks", "def two")}
        self.chunk_retriever = FakeDense(self.chunks)
        self.card_retriever = FakeDense(self.cards)
        self.closed = False

    def load(self):
        pass

    def close(self):
        self.closed = True


def fake_retrievers(config):
    base = FakeBase()
    engines = {"qwen3": {"chunks": FakeDense(base.chunks), "cards": FakeDense(base.cards)},
               "bge_m3": {"chunks": FakeDense(base.chunks, True), "cards": FakeDense(base.cards, True)}}
    return retrieval.SettingRetrievers(config, base=base, engines=engines)


ITEMS = [
    {"id": "e1", "source": "edos", "split": "test", "hateful_message": "women should not work",
     "gold_edos_label": LABELS["2.1"], "predicted_edos_label": LABELS["1.1"]},
    {"id": "m1", "source": "multiconan", "split": "dev", "hateful_message": "violence against women is fine",
     "gold_edos_label": None, "predicted_edos_label": LABELS["2.1"]},
]


class FakePrompt:
    def __init__(self, name):
        self.name = name

    def to_string(self, data):
        return f"{self.name}|{data.user_input}|{data.context}"


class FakeInput:
    def __init__(self, user_input, context):
        self.user_input, self.context = user_input, context


def fake_complete(api_key, body):
    """Judge 1 rates 2 when 'women' and 'violence' are both in the prompt, else 1 (cards) or 0;
    judge 2 answers once with an invalid rating, then like judge 1 (retried)."""
    prompt = body["messages"][0]["content"]
    name, message, passage = prompt.split("|")
    rating = 2 if "violence" in passage and "women" in message else 1 if passage.startswith("card") else 0
    if name == "j2" and not getattr(fake_complete, "seen", set()).__contains__(prompt):
        fake_complete.seen = getattr(fake_complete, "seen", set()) | {prompt}
        return "ok", {"choices": [{"message": {"content": "rating: high"}}], "usage": {"cost": 0.001}}, 0.1
    return "ok", {"choices": [{"message": {"content": f'```json\n{{"rating": {rating}}}\n```'}}],
                  "usage": {"cost": 0.001}, "provider": "p"}, 0.1


def config_in(tmp) -> RelevanceConfig:
    # Two judges here (the ragas averaging); the default single judge is tested in DefaultConfigTests.
    # Also the gold-label settings (off by default), to test them.
    return dataclasses.replace(RelevanceConfig(), output_dir=Path(tmp), k_max=4, eval_k=3, gold=True,
                               judge_model="vendor/judge", judge_workers=2, judges=2)


def run_pipeline(config):
    retrievers = fake_retrievers(config)
    with mock.patch.object(retrieval, "build_items", lambda c: [dict(i) for i in ITEMS]):
        retrieval.run_retrieval(config, retrievers)
    fake_complete.seen = set()
    with mock.patch.object(judge, "judge_prompts", lambda v: ([FakePrompt("j1"), FakePrompt("j2")], FakeInput)), \
            mock.patch("counterspeech_openrouter.complete", fake_complete), \
            mock.patch("unito_amazon.card_creation.openrouter_generation.load_api_key", lambda: "key"):
        judge.run_judge(config, versions=("custom",))
    return retrievers


class RetrievalTests(unittest.TestCase):
    def test_rankings_of_every_setting_and_retriever(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = config_in(tmp)
            retrievers = run_pipeline(config)
            self.assertEqual(retrievers.engines, {})  # every retriever closed
            rankings = list(read_jsonl(config.rankings_path))
            # EDOS: 6 settings + 3 gold; Multi-Target CONAN: 6; 2 retrievers each.
            self.assertEqual(len(rankings), (9 + 6) * 2)
            self.assertEqual({r["retriever"] for r in rankings}, {"qwen3", "bge_m3"})
            by_key = {(r["message_id"], r["setting"], r["retriever"]): r for r in rankings}
            ids = lambda key: [e["id"] for e in by_key[key]["ranking"]]
            self.assertTrue(all(len(r["ranking"]) == 4 for r in rankings))
            # Pools: card chunks are c1-c8; label filters use the predicted (or gold) label.
            self.assertTrue(set(ids(("e1", "card_chunks", "qwen3"))) <= {f"c{i}" for i in range(1, 9)})
            self.assertTrue(set(ids(("e1", "cards_label", "bge_m3"))) <= {"k1", "k2", "k3", "k4"})
            self.assertTrue(set(ids(("e1", "cards_label_gold", "qwen3"))) <= {"k5", "k6", "k7", "k8"})
            self.assertTrue(set(ids(("e1", "card_chunks_label", "bge_m3"))) <= {"c1", "c2", "c3", "c4"})
            self.assertEqual(by_key["e1", "card_chunks_label", "qwen3"]["pool_size"], 4)
            self.assertEqual(by_key["m1", "chunks", "bge_m3"]["pool_size"], 12)
            # The label query carries the category and its definition; the others the message.
            self.assertIn("threats of harm", by_key["e1", "chunks_label_query", "bge_m3"]["query"])
            self.assertEqual(by_key["e1", "chunks", "qwen3"]["query"], ITEMS[0]["hateful_message"])
            # Each retriever its own ranking (the fakes break ties in opposite orders).
            self.assertNotEqual(ids(("m1", "chunks", "qwen3")), ids(("m1", "chunks", "bge_m3")))
            texts = {p["id"]: p["text"] for p in read_jsonl(config.passages_path)}
            manifest = json.loads((Path(tmp) / "retrieval_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["pool_sizes"]["cards_label"], [4])
            self.assertEqual(manifest["retrievers"]["bge_m3"]["model"], "BAAI/bge-m3")
            self.assertEqual(set(texts), {e["id"] for r in rankings for e in r["ranking"]})

    def test_default_has_no_gold_and_two_retrievers(self):
        config = RelevanceConfig()
        self.assertFalse(config.gold)
        self.assertEqual(config.retrievers, ("qwen3", "bge_m3"))
        with tempfile.TemporaryDirectory() as tmp:
            config = dataclasses.replace(config, output_dir=Path(tmp), k_max=4)
            with mock.patch.object(retrieval, "build_items", lambda c: [dict(i) for i in ITEMS]):
                retrieval.run_retrieval(config, fake_retrievers(config))
            rankings = list(read_jsonl(config.rankings_path))
            self.assertEqual(len(rankings), (6 + 6) * 2)
            self.assertFalse(any(r["setting"].endswith("_gold") for r in rankings))

    def test_settings_for(self):
        self.assertEqual(len(settings_for("edos")), 9)
        self.assertEqual(len(settings_for("multiconan")), 6)
        self.assertEqual(len(settings_for("edos", gold=False)), 6)


class JudgeTests(unittest.TestCase):
    def test_parse_and_score(self):
        self.assertEqual(judge.parse_rating('{"rating": 2}'), 2)
        self.assertEqual(judge.parse_rating('Sure.\n```json\n{"rating": 0}\n```'), 0)
        self.assertIsNone(judge.parse_rating('{"rating": 3}'))
        self.assertIsNone(judge.parse_rating('{"rating": true}'))
        self.assertIsNone(judge.parse_rating("2"))
        self.assertEqual(judge.ragas_score(2, 1), 0.75)
        self.assertEqual(judge.ragas_score(None, 1), 0.5)
        self.assertIsNone(judge.ragas_score(None, None))
        self.assertEqual(judge.ragas_score(1), 0.5)

    def test_judge_resumes_and_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = config_in(tmp)
            run_pipeline(config)
            path = config.judgments_path(config.judge_model, "custom")
            records = list(read_jsonl(path))
            pairs = judge.pairs_to_judge(config)
            self.assertEqual(len(records), len(pairs))
            self.assertEqual(len({(r["message_id"], r["passage_id"]) for r in records}), len(pairs))
            self.assertTrue(all(r["status"] == "ok" for r in records))  # judge 2 retried after "rating: high"
            self.assertTrue(all(r["judge1"] == r["judge2"] and r["rating_sum"] == 2 * r["judge1"] for r in records))
            self.assertTrue(all(r["score"] == r["judge1"] / 2 for r in records))
            self.assertEqual(path.parent.name, "vendor__judge")
            self.assertEqual(path.name, "judgments_custom_2judges.jsonl")
            # Only the top-eval_k (3) of the rankings of 4 are judged.
            top = {(r["message_id"], e["id"]) for r in read_jsonl(config.rankings_path) for e in r["ranking"][:3]}
            self.assertEqual({(r["message_id"], r["passage_id"]) for r in records}, top)
            with mock.patch.object(judge, "judge_prompts", lambda v: ([FakePrompt("j1"), FakePrompt("j2")], FakeInput)), \
                    mock.patch("counterspeech_openrouter.complete", side_effect=AssertionError("no new calls")):
                judge.run_judge(config, versions=("custom",))  # everything judged: no request
            self.assertEqual(len(list(read_jsonl(path))), len(pairs))

    def test_retriever_filter_and_prompt_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = config_in(tmp)
            run_pipeline(config)
            qwen = dataclasses.replace(config, retrievers=("qwen3",))
            top = lambda c: {(r["message_id"], e["id"]) for r in read_jsonl(c.rankings_path)
                             if judge.in_scope(r, c) for e in r["ranking"][:3]}
            self.assertEqual({(p["message_id"], p["passage_id"]) for p in judge.pairs_to_judge(qwen)}, top(qwen))
            self.assertLess(len(judge.pairs_to_judge(qwen)), len(judge.pairs_to_judge(config)))
            no_gold = dataclasses.replace(config, gold=False)
            self.assertFalse(any(r["setting"].endswith("_gold") for r in read_jsonl(config.rankings_path)
                                 if judge.in_scope(r, no_gold)))
            # Other prompts (a new draft): every pair is judged again, metrics use only the new judgments.
            path = config.judgments_path(config.judge_model, "custom")
            before = len(list(read_jsonl(path)))
            calls = []

            def counting(api_key, body):
                calls.append(1)
                return fake_complete(api_key, body)

            with mock.patch.object(judge, "judge_prompts", lambda v: ([FakePrompt("j1"), FakePrompt("j2")], FakeInput)), \
                    mock.patch("counterspeech_openrouter.complete", counting):
                judge.run_judge(qwen, versions=("custom",))
            self.assertEqual(calls, [])  # same prompts: nothing to judge
            fake_complete.seen = set()
            renamed = lambda v: ([FakePrompt("j1"), FakePrompt("j2")], FakeInput)
            with mock.patch.object(FakePrompt, "to_string", lambda self, d: f"{self.name}|{d.user_input}|{d.context}|v2"), \
                    mock.patch.object(judge, "judge_prompts", renamed), \
                    mock.patch("counterspeech_openrouter.complete", lambda key, body: fake_complete(
                        key, {**body, "messages": [{"content": body["messages"][0]["content"].removesuffix("|v2")}]})), \
                    mock.patch("unito_amazon.card_creation.openrouter_generation.load_api_key", lambda: "key"):
                judge.run_judge(qwen, versions=("custom",))
            records = list(read_jsonl(path))
            self.assertEqual(len(records) - before, len(judge.pairs_to_judge(qwen)))
            latest = metrics.latest_judgments(path)
            self.assertEqual(set(latest), top(qwen))
            self.assertEqual(len({r["prompt_sha256"] for r in latest.values()}), 1)

    def test_request_body_for_models_without_sampling_parameters(self):
        config = dataclasses.replace(RelevanceConfig(), judge_model="anthropic/claude-haiku-5.5",
                                     judge_provider="anthropic", judge_temperature=None, judge_seed=None,
                                     judge_reasoning_effort="low")
        body = judge.request_body(config, "p")
        self.assertNotIn("temperature", body)
        self.assertNotIn("seed", body)
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertEqual(body["provider"], {"require_parameters": True, "order": ["anthropic"], "allow_fallbacks": False})
        default = judge.request_body(RelevanceConfig(), "p")  # Claude Haiku 5.5, anthropic, effort low
        self.assertEqual(default["model"], "anthropic/claude-haiku-5.5")
        self.assertNotIn("temperature", default)
        self.assertEqual(default["reasoning"], {"effort": "low"})
        other = judge.request_body(dataclasses.replace(RelevanceConfig(), judge_model="m", judge_provider=None,
                                                       judge_temperature=0.0, judge_seed=42,
                                                       judge_reasoning_effort=None), "p")
        self.assertEqual((other["temperature"], other["seed"]), (0.0, 42))
        self.assertNotIn("reasoning", other)
        self.assertNotIn("order", other["provider"])

    def test_refusals_are_not_retried(self):
        calls = []

        def refuse(api_key, body):
            calls.append(body)
            return "ok", {"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}],
                          "usage": {"cost": 0}}, 0.1

        config = dataclasses.replace(RelevanceConfig(), judge_model="m", judges=2)
        pair = {"dataset": "edos", "split": "test", "message_id": "e1", "passage_id": "c1", "corpus": "chunks",
                "hateful_message": "x", "passage": "y"}
        with mock.patch("counterspeech_openrouter.complete", refuse):
            record = judge.judge_pair("k", config, [FakePrompt("j1"), FakePrompt("j2")], FakeInput, pair, "custom")
        self.assertEqual(record["status"], "refused")
        self.assertEqual(len(calls), 2)  # one per judge, no retries
        self.assertEqual(record["finish_reasons"], ["content_filter", "content_filter"])

    def test_failed_ratings_are_recorded(self):
        def never_valid(api_key, body):
            return "ok", {"choices": [{"message": {"content": "no"}}], "usage": {"cost": 0}}, 0.1

        config = dataclasses.replace(RelevanceConfig(), judge_model="m", judge_max_retries=2, judges=2)
        pair = {"dataset": "edos", "split": "test", "message_id": "e1", "passage_id": "c1", "corpus": "chunks",
                "hateful_message": "x", "passage": "y"}
        with mock.patch("counterspeech_openrouter.complete", never_valid):
            record = judge.judge_pair("k", config, [FakePrompt("j1"), FakePrompt("j2")], FakeInput, pair, "custom")
        self.assertEqual(record["status"], "invalid_rating")
        self.assertIsNone(record["score"])
        self.assertEqual(len(record["usage"]), 4)  # 2 attempts per judge


class MetricsTests(unittest.TestCase):
    def test_metrics_table_and_plots(self):
        try:
            import ranx  # noqa: F401
        except ImportError:
            self.skipTest("ranx not installed")
        with tempfile.TemporaryDirectory() as tmp:
            config = config_in(tmp)
            run_pipeline(config)
            metrics.run_metrics(config, versions=("custom",))
            out = config.judge_dir(config.judge_model) / f"metrics_{config.run_name('custom')}"
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["unjudged_pairs"], 0)
            judgments = metrics.latest_judgments(config.judgments_path(config.judge_model, "custom"))
            rankings = {(r["message_id"], r["setting"], r["retriever"]): r for r in read_jsonl(config.rankings_path)}
            # CR@k by hand for one message and setting.
            record = rankings["m1", "cards", "qwen3"]
            top = [judgments["m1", e["id"]]["score"] for e in record["ranking"][:3]]
            values = summary["results"]["multiconan"]["dev"]["cards"]["qwen3"]
            self.assertAlmostEqual(values["cr"]["1"], top[0], places=4)
            self.assertAlmostEqual(values["cr"]["3"], sum(top) / 3, places=4)
            # P@k: relevant = sum of the ratings >= 2.
            relevant = [judgments["m1", e["id"]]["rating_sum"] >= 2 for e in record["ranking"][:3]]
            self.assertAlmostEqual(values["precision"]["3"], sum(relevant) / 3, places=4)
            self.assertTrue(all(0 <= values["ndcg"][str(k)] <= 1 for k in (1, 2, 3)))
            with (out / "per_message.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), (9 + 6) * 2)
            table = (out / "context_relevance.tex").read_text(encoding="utf-8")
            self.assertIn("Cards + EDOS filter (gold)", table)
            self.assertIn(r"\textbf{", table)
            self.assertTrue((out / "cr_at_k_edos_test.pdf").exists())
            self.assertTrue((out / "cr_at_k_multiconan_dev.png").exists())


class AnnotationTests(unittest.TestCase):
    def test_workbook_and_agreement(self):
        try:
            import krippendorff  # noqa: F401
        except ImportError:
            self.skipTest("krippendorff not installed")
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory() as tmp:
            config = config_in(tmp)
            run_pipeline(config)
            annotation.write_annotation_workbook(config, per_setting=2, seed=1)
            out = Path(tmp) / "human_eval"
            with (out / "context_relevance_annotation_key.csv").open(encoding="utf-8") as stream:
                key = list(csv.DictReader(stream))
            self.assertEqual(len({(r["message_id"], r["passage_id"]) for r in key}), len(key))
            # At most 2 datasets x 6 settings x 2 pairs: with one message per dataset the pools overlap
            # (the label pools are inside the others), so a setting may have fewer new pairs left.
            self.assertLessEqual(len(key), 2 * 6 * 2)
            self.assertGreaterEqual(len(key), 2 * 2 * 2)
            self.assertEqual({r["drawn_for"] for r in key if r["dataset"] == "edos"} & {"cards", "chunks"}, {"cards", "chunks"})
            judgments = metrics.latest_judgments(config.judgments_path(config.judge_model, "custom"))
            # Annotator A agrees with the judge, annotator B differs on the first row.
            for name, shift in (("A", 0), ("B", 1)):
                workbook = load_workbook(out / "context_relevance_annotation.xlsx")
                sheet = workbook["Annotation"]
                rows = {r["row_id"]: r for r in key}
                for number, line in enumerate(sheet.iter_rows(min_row=2), start=0):
                    row = rows[line[0].value]
                    rating = judgments[row["message_id"], row["passage_id"]]["judge1"]
                    line[3].value = (rating + shift) % 3 if number == 0 else rating
                workbook.save(Path(tmp) / f"{name}.xlsx")
            result = annotation.run_agreement(config, [Path(tmp) / "A.xlsx", Path(tmp) / "B.xlsx"], ("custom",))
            self.assertEqual(result["annotated"], {"A": len(key), "B": len(key)})
            custom = result["judges"]["custom"]
            self.assertEqual(custom["alpha_with_annotator_interval"]["A"], 1.0)
            self.assertLess(custom["alpha_with_annotator_interval"]["B"], 1.0)
            self.assertEqual(custom["exact_agreement_rounded"]["A"], 1.0)
            self.assertIsNotNone(result["alpha_annotators_ordinal"])


class DefaultConfigTests(unittest.TestCase):
    def test_one_judge_top_five_custom_only(self):
        config = RelevanceConfig()
        self.assertEqual((config.k_max, config.eval_k, config.judges, config.relevant_level), (10, 5, 1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            config = dataclasses.replace(config, output_dir=Path(tmp), k_max=4, eval_k=2,
                                         judge_model="vendor/judge", judge_workers=2)
            calls = []

            def counting(api_key, body):
                calls.append(body["messages"][0]["content"].split("|")[0])
                return fake_complete(api_key, body)

            with mock.patch.object(retrieval, "build_items", lambda c: [dict(i) for i in ITEMS]):
                retrieval.run_retrieval(config, fake_retrievers(config))
            with mock.patch.object(judge, "judge_prompts", lambda v: ([FakePrompt("j1"), FakePrompt("j2")], FakeInput)),                     mock.patch("counterspeech_openrouter.complete", counting),                     mock.patch("unito_amazon.card_creation.openrouter_generation.load_api_key", lambda: "key"):
                judge.run_judge(config)  # default versions: custom only
            pairs = judge.pairs_to_judge(config)
            self.assertEqual(len(calls), len(pairs))  # one request per pair
            self.assertEqual(set(calls), {"j1"})
            records = list(read_jsonl(config.judgments_path(config.judge_model, "custom")))
            self.assertEqual(config.judgments_path(config.judge_model, "custom").name, "judgments_custom.jsonl")
            self.assertTrue(all(r["judge2"] is None and r["rating_sum"] == r["judge1"] for r in records))
            self.assertFalse(config.judgments_path(config.judge_model, "ragas").exists())
            try:
                import ranx  # noqa: F401
            except ImportError:
                return
            metrics.run_metrics(config)
            summary = json.loads((config.judge_dir(config.judge_model) / "metrics_custom" / "summary.json")
                                 .read_text(encoding="utf-8"))
            values = summary["results"]["multiconan"]["dev"]["cards"]["qwen3"]
            self.assertEqual(set(values["cr"]), {"1", "2"})
            record = next(r for r in read_jsonl(config.rankings_path)
                          if (r["message_id"], r["setting"], r["retriever"]) == ("m1", "cards", "qwen3"))
            judged = {(r["message_id"], r["passage_id"]): r for r in records}
            relevant = [judged["m1", e["id"]]["judge1"] >= 1 for e in record["ranking"][:2]]
            self.assertAlmostEqual(values["precision"]["2"], sum(relevant) / 2, places=4)


class ItemsTests(unittest.TestCase):
    def test_items_come_from_the_split_with_labels(self):
        config = dataclasses.replace(RelevanceConfig(), datasets=("multiconan",), splits=("dev",), messages_per_split=3)
        try:
            items = retrieval.build_items(config)
        except FileNotFoundError as error:
            self.skipTest(str(error))
        self.assertEqual(len(items), 3)
        self.assertTrue(all(i["split"] == "dev" and i["predicted_edos_label"] for i in items))
        larger = retrieval.build_items(dataclasses.replace(config, messages_per_split=5))
        self.assertEqual([i["id"] for i in larger[:3]], [i["id"] for i in items])  # prefix


if __name__ == "__main__":
    unittest.main()
