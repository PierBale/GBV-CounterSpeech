"""CSEval judges (Hengle et al., NAACL 2025) through OpenRouter: G-Eval with GPT-6 Luna (default)
or the Auto-CSEval calibrated evaluation steps with another model (e.g. Claude Haiku 5.5).

Uses the CSEval package (github.com/AmeyHengle/CSEval, commit CSEVAL_COMMIT, installed with
  pip install --no-deps "cseval @ git+https://github.com/AmeyHengle/CSEval@<commit>")
for everything except the API client: aspect criteria, G-Eval step generation and scoring
prompts, score parsing with one retry, rank correlations and the unified score.

Judges (--judge):
  geval  G-Eval steps generated once by the model (geval_steps.json), as in the repository;
  auto   Auto-CSEval: the calibrated evaluation steps of the authors (cseval.judges.auto_cseval_judge),
         read from --steps-dir/<aspect>/<candidate>.txt; by default the candidates the author
         recommended (AUTHOR_CANDIDATES: can_118, can_120 for relevance), saved in auto_steps.json.
  e.g.  python cseval_luna.py meta --model anthropic/claude-haiku-5.5 --judge auto
        -> data/cseval_claude-haiku-5.5_auto (same CSEval test subset as the Luna run, same seed).

Stages (run from src with Python >= 3.11; API key OPENROUTER_API in the project .env):
  python cseval_luna.py pilot        # a few calls: response format, tokens, cost per call
  python cseval_luna.py meta         # G-Eval on a CSEval test subset (whole hate-speech groups,
                                     # ~200 items) + Pearson/Spearman/Kendall with the human scores
  python cseval_luna.py generations  # the same judge on our counter-speech: 200 messages per
                                     # dataset, the same messages for every strategy
  python cseval_luna.py ablation     # the judge on the counterspeech ablation of one generator
                                     # (data/counterspeech_ablation/<generator>/generations.csv):
                                     # --messages per dataset (test split), all 42 systems,
                                     # relevance, coherence and suitableness only; outputs in
                                     # <output dir>/ablation/<generator>/. The chosen judge:
    python cseval_luna.py ablation --model z-ai/glm-5.3-flash --judge auto --provider relace/fp4
        --output-dir ../data/cseval_glm-5.3-flash_relace_auto --generator qwen3-235b-a22b-2507 --messages 10
                                     # --systems A B ... scores only those systems (own subfolder);
                                     # --messages 0 scores every message of the splits

Deviations from the repository, forced by the model:
- GPT-6 Luna accepts no temperature: none is sent (the repository asks for 0); seed is sent.
  Claude models (anthropic/...) accept neither temperature nor seed: none is sent, the provider is
  pinned to Anthropic (no fallback) and the output limit is sent as max_tokens.
  Other models (e.g. deepseek/deepseek-v4.1-flash-1017) get the repository's temperature (0) and
  seed, and max_tokens; --provider pins one provider and quantization (e.g. deepinfra/fp8):
    python cseval_luna.py pilot --model deepseek/deepseek-v4.1-flash-1017 --judge auto --provider deepinfra/fp8
- It is a reasoning model: REASONING_ALLOWANCE tokens are added to the repository's output
  limits (64 for a score, 512 for the G-Eval steps), which otherwise would be spent reasoning.
- G-Eval uses one sampled score per item, as in the repository; the probability-weighted score
  of the original G-Eval needs logprobs, which the model does not return.
The G-Eval steps are generated once (geval_steps.json) and reused by every stage, so the
generations are scored with exactly the judge whose correlation was measured.
Every call is cached (cache.sqlite): rerunning a stage resumes without new calls.
Each stage writes <output dir>/<stage>/costs.json: calls, tokens and cost (usage.cost of every
OpenRouter response) of the new calls and of the cached ones reused, plus the account usage.
"""

import argparse
import hashlib
import json
import random
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats

from cseval.aspects import ALL_ASPECTS, SPECS, Aspect
from cseval.data import Item, download, load_dataset
from cseval.evaluation import correlate, unified_score
from cseval.judges import PromptJudge, auto_cseval_judge, geval_judge
from cseval.llm import Request

from unito_amazon.card_creation.io import read_jsonl, write_json
from unito_amazon.card_creation.openrouter_generation import (
    BASE_URL, TRANSIENT_STATUSES, git_state, headers, key_usage, load_api_key, print_key_usage,
)
from unito_amazon.counterspeech_experiment.config import PROJECT_ROOT, pairs_for, strategies_for

CSEVAL_COMMIT = "51f5829edd696a8a699372004a7aa11d510d9ce3"
MODEL = "openai/gpt-6-luna"
REASONING_ALLOWANCE = 4096
OUTPUT_DIR = PROJECT_ROOT / "data" / "cseval_luna"
STEPS_DIR = PROJECT_ROOT / "CSEval prompt" / "runs-200"
# Calibrated evaluation steps recommended by the CSEval author for each aspect.
AUTHOR_CANDIDATES = {"relevance": "can_120", "coherence": "can_118", "aggressiveness": "can_118",
                     "suitableness": "can_118"}
GENERATIONS = PROJECT_ROOT / "data" / "counterspeech_v2" / "generations.jsonl"
SEED = 42


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class OpenRouterLLM:
    """The `LLM` protocol of cseval (complete(Request) -> str) over OpenRouter: thread-safe,
    cached in sqlite, records tokens and cost of every new call."""

    def __init__(self, model: str, effort: str, cache: Path, api_key: str, provider: str | None = None):
        self.base_model, self.effort, self.api_key, self.provider = model, effort, api_key, provider
        # Claude on OpenRouter: no temperature / seed, Anthropic only, max_tokens.
        self.anthropic = model.startswith("anthropic/")
        # GPT models: seed, no temperature, max_completion_tokens. Every other model (e.g. DeepSeek):
        # the repository's temperature (0) and seed, max_tokens.
        self.sends_temperature = not (self.anthropic or model.startswith("openai/"))
        # Part of the cache key: changing the reasoning effort, the temperature or the provider never
        # reuses old answers (the suffixes are absent for the earlier Luna / Haiku runs, whose cache stays valid).
        self.model = (f"{model}|reasoning={effort}|allowance={REASONING_ALLOWANCE}"
                      + ("|temperature=request" if self.sends_temperature else "")
                      + (f"|provider={provider}" if provider else ""))
        self.lock = threading.Lock()
        self.db = sqlite3.connect(cache, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, body TEXT, response TEXT, "
                        "finish_reason TEXT, usage TEXT, provider TEXT, created TEXT)")
        self.stats = Counter()

    def body(self, request: Request) -> dict:
        limit = "max_completion_tokens" if self.base_model.startswith("openai/") else "max_tokens"
        body = {"model": self.base_model,
                "messages": [{"role": role, "content": content} for role, content in request.messages],
                limit: request.max_tokens + REASONING_ALLOWANCE,
                "reasoning": {"effort": self.effort},
                "provider": {"require_parameters": True},
                "usage": {"include": True}}
        if self.anthropic:
            body["provider"].update({"order": ["anthropic"], "allow_fallbacks": False})
        elif request.seed is not None:
            body["seed"] = request.seed
        if self.sends_temperature:
            body["temperature"] = request.temperature
        if self.provider:  # one provider (and quantization) for every call, no fallback
            body["provider"].update({"order": [self.provider], "allow_fallbacks": False})
        return body

    def complete(self, request: Request) -> str:
        key = request.key(self.model)
        with self.lock:
            row = self.db.execute("SELECT response, usage FROM calls WHERE key = ?", (key,)).fetchone()
            if row is not None:
                self.count(json.loads(row[1] or "{}"), "cached_")
                return row[0]
        body = self.body(request)
        for attempt in range(8):
            try:
                response = requests.post(f"{BASE_URL}/chat/completions", json=body,
                                         headers=headers(self.api_key), timeout=180)
            except requests.RequestException:
                response = None
            if response is not None and response.status_code == 200 and "choices" in (data := response.json()):
                break
            status = None if response is None else response.status_code
            if status == 403:
                # Input flagged by the provider's moderation (the hate speech): no score for this
                # call, not cached, counted in the stats; the item ends up unparsed.
                with self.lock:
                    self.stats["moderated"] += 1
                return ""
            if status is not None and status not in TRANSIENT_STATUSES:
                raise RuntimeError(f"HTTP {status}: {response.text[:500]}")
            time.sleep(min(60, 2 ** attempt))
        else:
            raise RuntimeError(f"No answer after 8 attempts (last status {status}).")
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (key, json.dumps(body, ensure_ascii=False), text, choice.get("finish_reason"),
                             json.dumps(usage), data.get("provider"), now()))
            self.db.commit()
            self.stats["finish_" + str(choice.get("finish_reason"))] += 1
            self.count(usage, "")
        return text

    def count(self, usage: dict, prefix: str) -> None:
        """Calls, tokens and cost (usage.cost of OpenRouter, in USD) of new ('') or cached
        ('cached_': the cost paid when the call was first made) calls. Call under self.lock."""
        self.stats[prefix + "calls"] += 1
        self.stats[prefix + "prompt_tokens"] += usage.get("prompt_tokens") or 0
        self.stats[prefix + "completion_tokens"] += usage.get("completion_tokens") or 0
        self.stats[prefix + "reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        self.stats[prefix + "cost_microusd"] += round(1e6 * (usage.get("cost") or 0))

    def costs(self) -> dict:
        """Cost of the calls of this run: new ones, and cached ones reused from earlier runs."""
        def part(prefix):
            calls, cost = self.stats[prefix + "calls"], self.stats[prefix + "cost_microusd"] / 1e6
            return {"calls": calls, "cost_usd": round(cost, 6),
                    "cost_per_call_usd": round(cost / calls, 8) if calls else None,
                    **{f"{t}_tokens": self.stats[f"{prefix}{t}_tokens"] for t in ("prompt", "completion", "reasoning")}}
        new, cached = part(""), part("cached_")
        calls = new["calls"] + cached["calls"]
        total = new["cost_usd"] + cached["cost_usd"]
        return {"model": self.base_model, "reasoning_effort": self.effort, "source": "usage.cost of each OpenRouter response",
                "new_calls": new, "cached_calls": cached,
                "all_calls": {"calls": calls, "cost_usd": round(total, 6),
                              "cost_per_call_usd": round(total / calls, 8) if calls else None},
                "moderated_calls": self.stats["moderated"],
                "finish_reasons": {k[7:]: v for k, v in self.stats.items() if k.startswith("finish_")}}

    def report(self) -> str:
        s = self.stats
        calls = s["calls"]
        cost = s["cost_microusd"] / 1e6
        per_call = f", {cost / calls:.6f} $/call, reasoning {s['reasoning_tokens'] / calls:.0f} tok/call" if calls else ""
        finishes = {k[7:]: v for k, v in s.items() if k.startswith("finish_")}
        return (f"new calls {calls}, cache hits {s['cached_calls']}, moderated {s['moderated']}, "
                f"cost {cost:.4f} ${per_call}, finish reasons {finishes}")


def build_judge(args, llm: OpenRouterLLM) -> PromptJudge:
    """G-Eval judge of cseval (steps generated once, then read from geval_steps.json), or the
    Auto-CSEval judge with the calibrated steps of --steps-dir (recorded in auto_steps.json)."""
    if args.judge == "auto":
        return auto_judge(args, llm)
    path = args.output_dir / "geval_steps.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["llm"] != llm.model:
            raise SystemExit(f"{path} was made with {saved['llm']}, not {llm.model}: use another --output-dir.")
        steps = {Aspect(aspect): text for aspect, text in saved["steps"].items()}
        judge = PromptJudge(llm, "g-eval", steps)
    else:
        judge = geval_judge(llm, ALL_ASPECTS)
        if any(not judge.steps[aspect] for aspect in ALL_ASPECTS):
            raise SystemExit(f"Empty G-Eval steps: {judge.steps}. Raise REASONING_ALLOWANCE.")
        write_json(path, {"llm": llm.model, "created": now(),
                          "steps": {aspect.value: judge.steps[aspect] for aspect in ALL_ASPECTS}})
    return judge


def auto_judge(args, llm: OpenRouterLLM) -> PromptJudge:
    candidates = dict(AUTHOR_CANDIDATES, **dict(entry.split("=", 1) for entry in args.candidates or []))
    steps, sources = {}, {}
    for aspect in ALL_ASPECTS:
        path = args.steps_dir / aspect.value / f"{candidates[aspect.value]}.txt"
        text = path.read_text(encoding="utf-8")
        steps[aspect] = text
        sources[aspect.value] = {"candidate": candidates[aspect.value], "file": str(path),
                                 "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    saved = args.output_dir / "auto_steps.json"
    if saved.exists():
        before = json.loads(saved.read_text(encoding="utf-8"))
        if before["llm"] != llm.model or before["sources"] != sources:
            raise SystemExit(f"{saved} was made with other steps or another model: use another --output-dir.")
    else:
        write_json(saved, {"llm": llm.model, "created": now(), "sources": sources,
                           "steps": {aspect.value: text for aspect, text in steps.items()}})
    return auto_cseval_judge(llm, steps)


def score_all(judge: PromptJudge, items: list[Item], workers: int, aspects=ALL_ASPECTS) -> list:
    """cseval's score_items, in parallel: one PromptJudge.score per (item, aspect)."""
    jobs = [(item, aspect) for item in items for aspect in aspects]
    done = []

    def run(job):
        prediction = judge.score(*job)
        done.append(1)
        if len(done) % 200 == 0 or len(done) == len(jobs):
            print(f"  {len(done)}/{len(jobs)}  {judge.llm.report()}", flush=True)
        return prediction

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run, jobs))


def cseval_data(args):
    data_dir = args.output_dir / "CSEval-hf"
    if not (data_dir / "cs-eval.csv").exists():
        download(data_dir)
    return load_dataset(data_dir)


def cseval_subset(dataset, size: int, seed: int) -> list[Item]:
    """Whole hate-speech groups of the test set (rows outside dev.csv) in random order until
    `size` items: the per-hate-speech (sample-level) correlation needs several responses per group."""
    groups = defaultdict(list)
    for item in dataset.test_set():
        groups[item.hs_id].append(item)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    chosen = []
    for hs in order:
        if len(chosen) >= size:
            break
        chosen += groups[hs]
    return chosen


def correlations(pred: list, gold: list, groups: list, resamples: int, seed: int) -> dict:
    """Pearson, Spearman and Kendall tau-b, at dataset level (one correlation, with a 95%
    percentile bootstrap interval over items) and at sample level (mean over hate-speech groups,
    groups without variance skipped, as in cseval). Spearman/Kendall come from cseval.correlate."""
    out = {}
    for level in ("dataset", "sample"):
        corr = correlate(pred, gold, groups, level)
        out[level] = {"spearman": corr.spearman, "kendall": corr.kendall, "n": corr.n, "groups": corr.groups}
    by_group = defaultdict(list)
    for p, g, h in zip(pred, gold, groups):
        if p is not None and g is not None:
            by_group[h].append((p, g))
    pearsons = [stats.pearsonr(*zip(*rows)).statistic for rows in by_group.values()
                if len(rows) > 1 and len({p for p, _ in rows}) > 1 and len({g for _, g in rows}) > 1]
    out["sample"]["pearson"] = float(np.mean(pearsons)) if pearsons else float("nan")

    x, y = map(np.array, zip(*[(p, g) for p, g in zip(pred, gold) if p is not None and g is not None]))
    functions = {"pearson": lambda a, b: stats.pearsonr(a, b).statistic,
                 "spearman": lambda a, b: stats.spearmanr(a, b).statistic,
                 "kendall": lambda a, b: stats.kendalltau(a, b, variant="b").statistic}
    out["dataset"]["pearson"] = float(functions["pearson"](x, y))
    for name, function in functions.items():
        ci = stats.bootstrap((x, y), function, paired=True, vectorized=False, n_resamples=resamples,
                             method="percentile", random_state=seed).confidence_interval
        out["dataset"][f"{name}_ci95"] = [float(ci.low), float(ci.high)]
    return out


def manifest(args, llm: OpenRouterLLM, **extra) -> dict:
    judge = ("g-eval (cseval.judges.geval_judge), 1 retry" if args.judge == "geval" else
             f"auto-cseval (cseval.judges.auto_cseval_judge, steps of {args.steps_dir}), 1 retry")
    return {"created": now(), "stage": args.stage, "model": args.model, "reasoning_effort": args.reasoning_effort,
            "reasoning_allowance": REASONING_ALLOWANCE,
            "temperature": "the repository's (0)" if llm.sends_temperature else "not supported, not sent",
            "provider": llm.provider or ("anthropic" if llm.anthropic else "OpenRouter routing"),
            "seed_sent": not llm.anthropic, "cseval_commit": CSEVAL_COMMIT, "judge": judge,
            "seed": args.seed, "git": git_state(PROJECT_ROOT), "costs": llm.costs(), **extra}


def run_pilot(args, llm):
    dataset = cseval_data(args)
    judge = build_judge(args, llm)
    items = cseval_subset(dataset, args.pilot_items, args.seed + 1)[:args.pilot_items]
    for prediction in score_all(judge, items, args.workers):
        print(f"{prediction.aspect.value:15s} score={prediction.score} attempts={prediction.attempts} "
              f"response={prediction.response!r}")
    print(llm.report())
    providers = Counter(row[0] for row in llm.db.execute("SELECT provider FROM calls"))
    print(f"Providers that answered (cache): {dict(providers)}")
    if llm.stats["calls"]:
        per_call = llm.stats["cost_microusd"] / 1e6 / llm.stats["calls"]
        meta = 4 * args.size
        print(f"Estimate for meta ({meta} scoring calls, ~{args.size} items x 4 aspects): {meta * per_call:.2f} $")
        for messages in (300, 50):  # the counter-speech ablation: 32 systems x 2 datasets x 3 aspects
            calls = 32 * 2 * messages * 3
            print(f"Estimate for the ablation, {messages} messages per dataset ({calls} calls): {calls * per_call:.2f} $")


def run_meta(args, llm):
    dataset = cseval_data(args)
    judge = build_judge(args, llm)
    items = cseval_subset(dataset, args.size, args.seed)
    print(f"CSEval test subset: {len(items)} items, {len({i.hs_id for i in items})} hate speeches")
    predictions = score_all(judge, items, args.workers)
    out = args.output_dir / "meta"
    out.mkdir(parents=True, exist_ok=True)
    by_uuid = {item.uuid: item for item in items}
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for p in predictions:
            handle.write(json.dumps({"uuid": p.uuid, "hs_id": by_uuid[p.uuid].hs_id, "aspect": p.aspect.value,
                                     "score": p.score, "gold": by_uuid[p.uuid].gold[p.aspect],
                                     "attempts": p.attempts, "response": p.response}, ensure_ascii=False) + "\n")
    results = {}
    for aspect in ALL_ASPECTS:
        rows = [p for p in predictions if p.aspect == aspect]
        pred = [p.score for p in rows]
        gold = [by_uuid[p.uuid].gold[aspect] for p in rows]
        results[aspect.value] = correlations(pred, gold, [by_uuid[p.uuid].hs_id for p in rows],
                                             args.bootstrap, args.seed)
        results[aspect.value]["unparsed"] = sum(score is None for score in pred)
    write_json(out / "correlations.json", results)
    write_json(out / "manifest.json", manifest(args, llm, data_fingerprint=dataset.fingerprint,
                                               subset_size=len(items), subset_uuids=[i.uuid for i in items]))
    for level in ("sample", "dataset"):
        print(f"\n{level}-level  " + "  ".join(f"{name[:3]} r/rho/tau" for name in results))
        print(" " * 15 + "  ".join(f"{r[level]['pearson']:.3f}/{r[level]['spearman']:.3f}/{r[level]['kendall']:.3f}"
                                   for r in results.values()))
    print(llm.report())


def run_generations(args, llm):
    judge = build_judge(args, llm)
    records = defaultdict(dict)
    for record in read_jsonl(args.generations):
        records[(record["source"], record["id"])][record["generation_strategy"]] = record
    items, meta, chosen = [], {}, {}
    for source in ("edos", "multiconan"):
        strategies = strategies_for(source)
        ids = sorted(i for s, i in records if s == source)
        chosen[source] = sorted(random.Random(f"{args.seed}|{source}").sample(ids, args.messages))
        for message_id in chosen[source]:
            for strategy in strategies:
                record = records[(source, message_id)][strategy]
                uuid = f"{source}|{message_id}|{strategy}"
                items.append(Item(uuid=uuid, hs_id=message_id, hatespeech=record["hateful_message"].strip(),
                                  counterspeech=(record["generated_counter_speech"] or "").strip(),
                                  reference="", cs_type="", annotator="", gold={}, in_dev=False))
                meta[uuid] = (source, message_id, strategy)
    print(f"Scoring {len(items)} responses x {len(ALL_ASPECTS)} aspects")
    predictions = score_all(judge, items, args.workers)
    out = args.output_dir / "generations"
    out.mkdir(parents=True, exist_ok=True)
    scores = defaultdict(dict)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for p in predictions:
            source, message_id, strategy = meta[p.uuid]
            scores[(source, message_id, strategy)][p.aspect] = p.score
            handle.write(json.dumps({"source": source, "id": message_id, "strategy": strategy, "aspect": p.aspect.value,
                                     "score": p.score, "attempts": p.attempts, "response": p.response},
                                    ensure_ascii=False) + "\n")

    def unified(values):
        if any(values.get(a) is None for a in ALL_ASPECTS):
            return None
        return unified_score(values[Aspect.RELEVANCE], values[Aspect.AGGRESSIVENESS],
                             values[Aspect.COHERENCE], values[Aspect.SUITABLENESS])

    summary = {"messages_per_dataset": args.messages, "message_ids": chosen, "datasets": {}}
    for source in ("edos", "multiconan"):
        systems = {}
        for strategy in strategies_for(source):
            rows = [scores[(source, m, strategy)] for m in chosen[source]]
            entry = {}
            for aspect in ALL_ASPECTS:
                values = [r[aspect] for r in rows if r[aspect] is not None]
                entry[aspect.value] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                                       "n": len(values), "unparsed": len(rows) - len(values)}
            values = [u for r in rows if (u := unified(r)) is not None]
            entry["unified"] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "n": len(values)}
            systems[strategy] = entry
        pairs = {}
        for a, b in pairs_for(source):
            both = [(unified(scores[(source, m, a)]), unified(scores[(source, m, b)])) for m in chosen[source]]
            both = [(x, y) for x, y in both if x is not None and y is not None]
            diff = [y - x for x, y in both]
            pairs[f"{a}|{b}"] = {"n": len(both), "mean_b_minus_a": float(np.mean(diff)),
                                 "b_better": sum(d > 0 for d in diff), "a_better": sum(d < 0 for d in diff),
                                 "wilcoxon_p": float(stats.wilcoxon(diff).pvalue) if any(diff) else 1.0}
        summary["datasets"][source] = {"systems": systems, "pairs_unified": pairs}
    summary["manifest"] = manifest(args, llm, generations=str(args.generations))
    write_json(out / "summary.json", summary)
    for source, data in summary["datasets"].items():
        print(f"\n{source}: " + " | ".join(f"{a[:3]}" for a in [*map(str, ALL_ASPECTS), "unified"]))
        for strategy, entry in data["systems"].items():
            print(f"  {strategy:22s} " + " | ".join(f"{entry[a]['mean']:.2f}" for a in
                                                     [*(x.value for x in ALL_ASPECTS), "unified"]))
    print(llm.report())


ABLATION_KEYS = ["source", "split", "id", "system", "k", "evidence_type", "retrieval_setting",
                 "edos_retrieval", "edos_generation"]


def ablation_messages(frame: pd.DataFrame, source: str, n: int, seed: int) -> list[str]:
    """The first n message ids of a seeded shuffle: the sample is nested (raising n keeps the
    messages already scored, which come from the cache) and the same for every generator."""
    order = sorted(frame.loc[frame.source == source, "id"].unique())
    random.Random(f"{seed}|{source}").shuffle(order)
    return sorted(order[:n] if n > 0 else order)  # n = 0: every message


def run_ablation(args, llm):
    """The judge on the counterspeech ablation (data/counterspeech_ablation/<generator>/generations.csv):
    --messages messages per dataset of --splits (0 = all), every system of each message or only
    --systems, --aspects only."""
    judge = build_judge(args, llm)
    aspects = [Aspect(a) for a in args.aspects]
    path = args.ablation_csv or PROJECT_ROOT / "data" / "counterspeech_ablation" / args.generator / "generations.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    if args.message_ids:  # an explicit message set ({source: [ids]}), whatever their split in the generations
        wanted = json.loads(args.message_ids.read_text(encoding="utf-8"))["message_ids"]
        frame = frame[[str(i) in set(map(str, wanted.get(s, []))) for s, i in zip(frame.source, frame.id)]]
    else:
        frame = frame[frame.split.isin(args.splits)]
    if args.systems:
        unknown = set(args.systems) - set(frame.system)
        if unknown:
            raise SystemExit(f"Unknown systems: {sorted(unknown)}")
        frame = frame[frame.system.isin(args.systems)]
    chosen = {source: ablation_messages(frame, source, 0 if args.message_ids else args.messages, args.seed)
              for source in sorted(frame.source.unique())}
    if args.message_ids:
        assert {s: len(i) for s, i in chosen.items()} == {s: len(i) for s, i in wanted.items()}, "messages not found"
    rows = pd.concat([frame[(frame.source == s) & frame.id.isin(ids)] for s, ids in chosen.items()])
    rows = rows.sort_values(["source", "id", "system"]).reset_index(drop=True)
    items = [Item(uuid=f"{r.source}|{r.id}|{r.system}", hs_id=r.id, hatespeech=r.hateful_message.strip(),
                  counterspeech=r.generated_counter_speech.strip(), reference="", cs_type="", annotator="",
                  gold={}, in_dev=False) for r in rows.itertuples()]
    print(f"{args.generator}: {len(items)} counterspeeches ({', '.join(f'{s} {len(i)}' for s, i in chosen.items())} "
          f"messages, {rows.system.nunique()} systems) x {len(aspects)} aspects = {len(items) * len(aspects)} calls")
    predictions = score_all(judge, items, args.workers, aspects)

    out = args.stage_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for p in predictions:
            source, message_id, system = p.uuid.split("|")
            handle.write(json.dumps({"source": source, "id": message_id, "system": system, "aspect": p.aspect.value,
                                     "score": p.score, "attempts": p.attempts, "response": p.response},
                                    ensure_ascii=False) + "\n")
    scores = defaultdict(dict)
    for p in predictions:
        scores[p.uuid][p.aspect.value] = p.score
    wide = rows[ABLATION_KEYS].copy()
    for aspect in args.aspects:
        wide[aspect] = [scores[f"{r.source}|{r.id}|{r.system}"][aspect] for r in rows.itertuples()]
    wide.to_csv(out / "scores.csv", index=False)

    summary = {"generator": args.generator, "generations": str(path), "splits": args.splits,
               "aspects": args.aspects, "systems": args.systems or "all",
               "messages_per_dataset": "from " + str(args.message_ids) if args.message_ids else args.messages or "all",
               "message_ids": chosen,
               "unparsed": {a: int(wide[a].isna().sum()) for a in args.aspects}, "datasets": {}}
    for source, part in wide.groupby("source"):
        summary["datasets"][source] = {
            system: {a: {"mean": float(g[a].mean()), "sd": float(g[a].std()), "n": int(g[a].notna().sum())}
                     for a in args.aspects}
            for system, g in part.groupby("system")}
    summary["manifest"] = manifest(args, llm, generations=str(path))
    write_json(out / "summary.json", summary)
    for source, systems in summary["datasets"].items():
        print(f"\n{source} ({len(chosen[source])} messages): " + " | ".join(a[:3] for a in args.aspects))
        for system, entry in systems.items():
            print(f"  {system:28s} " + " | ".join(f"{entry[a]['mean']:.2f}" for a in args.aspects))
    print(f"Unparsed: {summary['unparsed']}")
    print(llm.report())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["pilot", "meta", "generations", "ablation"])
    parser.add_argument("--output-dir", type=Path,
                        help=f"default {OUTPUT_DIR} for Luna G-Eval, else data/cseval_<model>_<judge>")
    parser.add_argument("--model", default=MODEL, help="OpenRouter model id of the judge")
    parser.add_argument("--judge", choices=["geval", "auto"], default="geval",
                        help="geval: generated G-Eval steps; auto: the calibrated Auto-CSEval steps")
    parser.add_argument("--steps-dir", type=Path, default=STEPS_DIR, help="auto: <dir>/<aspect>/<candidate>.txt")
    parser.add_argument("--candidates", nargs="+", metavar="ASPECT=CANDIDATE",
                        help=f"auto: override the author's choice {AUTHOR_CANDIDATES}")
    parser.add_argument("--provider", help="one OpenRouter provider for every call, no fallback "
                                           "(e.g. deepinfra/fp8 for DeepSeek); default: OpenRouter routing")
    parser.add_argument("--generations", type=Path, default=GENERATIONS)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--size", type=int, default=200, help="CSEval test items (whole hate-speech groups)")
    parser.add_argument("--messages", type=int, default=200,
                        help="messages per dataset for the generations and the ablation (ablation: 0 = all)")
    parser.add_argument("--generator", default="qwen3-235b-a22b-2507",
                        help="ablation: folder of data/counterspeech_ablation")
    parser.add_argument("--ablation-csv", type=Path, help="ablation: default data/counterspeech_ablation/<generator>/generations.csv")
    parser.add_argument("--splits", nargs="+", default=["test"], help="ablation: splits of the messages")
    parser.add_argument("--message-ids", type=Path, help="ablation: score exactly these messages (JSON with "
                        "'message_ids': {source: [ids]}, e.g. from cseval_test_messages.py), instead of --splits and "
                        "--messages; outputs in a subfolder named after the file")
    parser.add_argument("--systems", nargs="+", help="ablation: only these systems (default all 42); outputs in "
                        "<output dir>/ablation/<generator>/<systems joined by __>__<messages or all>")
    parser.add_argument("--aspects", nargs="+", default=["relevance", "coherence", "suitableness"],
                        choices=[a.value for a in ALL_ASPECTS], help="ablation: aspects to score")
    parser.add_argument("--pilot-items", type=int, default=3)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = (OUTPUT_DIR if (args.model, args.judge) == (MODEL, "geval") else
                           PROJECT_ROOT / "data" / f"cseval_{args.model.split('/')[-1]}_{args.judge}")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Outputs of the stage; the ablation has one folder per generator.
    args.stage_dir = args.output_dir / args.stage / (args.generator if args.stage == "ablation" else "")
    # A subset of systems or splits other than test: its own folder, so the main run (all systems, test) stays
    if args.stage == "ablation" and (args.systems or args.splits != ["test"] or args.message_ids):
        parts = ["__".join(sorted(args.systems))] if args.systems else []
        if args.message_ids:
            args.stage_dir /= "__".join(parts + [args.message_ids.stem])
        else:
            parts += ["_".join(args.splits)] if args.splits != ["test"] else []
            args.stage_dir /= "__".join(parts) + f"__{args.messages or 'all'}"

    api_key = load_api_key()
    before = key_usage(api_key)
    print_key_usage("OpenRouter before", before)
    llm = OpenRouterLLM(args.model, args.reasoning_effort, args.output_dir / "cache.sqlite", api_key, args.provider)
    started = now()
    {"pilot": run_pilot, "meta": run_meta, "generations": run_generations,
     "ablation": run_ablation}[args.stage](args, llm)
    after = key_usage(api_key)
    print_key_usage("OpenRouter after", after)

    # Costs of this run, next to the stage outputs (the account usage may lag a few minutes).
    costs = {"stage": args.stage, "started": started, "finished": now(), **llm.costs(),
             "openrouter_key_usage_before": before, "openrouter_key_usage_after": after}
    path = args.stage_dir / "costs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, costs)
    total, new = costs["all_calls"], costs["new_calls"]
    print(f"Costs written to {path}: {total['calls']} calls, {total['cost_usd']:.4f} $ "
          f"({new['calls']} new for {new['cost_usd']:.4f} $, the rest from the cache)")


if __name__ == "__main__":
    main()
