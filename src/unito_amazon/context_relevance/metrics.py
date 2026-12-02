"""Context-relevance metrics per dataset, split, setting and retriever, for k = 1..eval_k.

  CR@k    mean over messages of the mean ragas ContextRelevance score (0-1) of the top-k passages
          (the passage-level version of the ragas metric);
  P@k     ranx precision@k, a passage being relevant if its mean rating is >= 1 ("partially
          relevant" or better);
  nDCG@k  ranx ndcg@k (Jarvelin & Kekalainen), graded relevance = sum of the ratings (0-2 with one judge).
The qrels of a message pool the judgments of every setting and retriever (as in TREC pooling),
so the ideal ranking of nDCG is the same for all of them and the values are comparable even if
the pools differ (whole document base vs the 15 cards of a label). Passages without a valid
judgment are left out of CR@k and count as not relevant in P@k / nDCG@k; their number is reported.

Writes to judges/<model>/metrics_<version>/: summary.json, metrics.csv (long format),
per_message.csv (CR@k, P@k, nDCG@k of every message, for paired tests), context_relevance.tex
(test split, k in TABLE_KS) and cr_at_k_<dataset>_<split>.pdf/.png (CR@k against k).
"""

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from statistics import fmean

from unito_amazon.card_creation.io import read_jsonl, write_json

from .config import (DEFAULT_VERSIONS, GOLD_SUFFIX, LABEL_SETTINGS, RETRIEVER_NAMES, SETTINGS,
                     RelevanceConfig, setting_name, settings_for)

METRICS = ("cr", "precision", "ndcg")
METRIC_NAMES = {"cr": "CR", "precision": "P", "ndcg": "nDCG"}
TABLE_KS = (1, 3, 5, 10)  # those up to eval_k
DATASET_NAMES = {"edos": "EDOS", "multiconan": "Multi-Target CONAN"}

# Plot encoding: colour = corpus and pool (validated palette, all pairs), line = use of the EDOS label.
POOL_COLOURS = {"chunks": "#257de0", "card_chunks": "#f47230", "cards": "#00b894"}
POOL_MARKERS = {"chunks": "o", "card_chunks": "s", "cards": "^"}
LABEL_PAIRS = {"chunks_label_query": "chunks", "card_chunks_label": "card_chunks", "cards_label": "cards"}


def latest_judgments(path) -> dict[tuple[str, str], dict]:
    """(message, passage) -> the last valid judgment made with the most recent prompts (prompt_sha256
    of the last valid record): judgments of an earlier prompt draft are left out."""
    records = [r for r in (read_jsonl(path) if path.exists() else []) if r["status"] == "ok"]
    if not records:
        return {}
    current = records[-1].get("prompt_sha256")
    return {(r["message_id"], r["passage_id"]): r for r in records if r.get("prompt_sha256") == current}


def evaluate_group(rankings: list[dict], judgments: dict, config: RelevanceConfig) -> tuple[dict, dict]:
    """Mean metrics for k = 1..eval_k and the per-message values of one setting and retriever."""
    from ranx import Qrels, Run, evaluate

    messages = [record["message_id"] for record in rankings]
    qrels = {message: {} for message in messages}
    for (message, passage), record in judgments.items():
        if message in qrels:
            qrels[message][passage] = record["rating_sum"]
    run = {record["message_id"]: {entry["id"]: float(config.eval_k + 1 - entry["rank"])
                                  for entry in record["ranking"][:config.eval_k]} for record in rankings}
    names = [f"precision@{k}-l{config.relevant_level}" for k in range(1, config.eval_k + 1)]
    names += [f"ndcg@{k}" for k in range(1, config.eval_k + 1)]
    # ranx needs at least one judged passage per query; messages without any count as 0.
    judged = [m for m in messages if qrels[m]]
    per_query = {}
    if judged:
        ranx_run = Run({m: run[m] for m in judged})
        evaluate(Qrels({m: qrels[m] for m in judged}), ranx_run, names, make_comparable=True)
        per_query = ranx_run.scores  # metric -> query -> score
    per_message = {}
    for message, record in zip(messages, rankings):
        values = {}
        for k in range(1, config.eval_k + 1):
            top = [judgments.get((message, entry["id"])) for entry in record["ranking"][:k]]
            known = [j["score"] for j in top if j is not None]
            values[f"cr@{k}"] = fmean(known) if known else None
            values[f"precision@{k}"] = float(per_query.get(f"precision@{k}-l{config.relevant_level}", {}).get(message, 0.0))
            values[f"ndcg@{k}"] = float(per_query.get(f"ndcg@{k}", {}).get(message, 0.0))
        per_message[message] = values
    means = {}
    for metric in METRICS:
        means[metric] = {}
        for k in range(1, config.eval_k + 1):
            known = [v[f"{metric}@{k}"] for v in per_message.values() if v[f"{metric}@{k}"] is not None]
            means[metric][k] = round(fmean(known), 4) if known else None
    return means, per_message


def run_metrics(config: RelevanceConfig, versions=DEFAULT_VERSIONS) -> None:
    if not config.judge_model:
        raise ValueError("Choose the judge model whose judgments to evaluate (--judge-model).")
    from .judge import in_scope, require_retrieval, selected_messages

    require_retrieval(config)
    messages = selected_messages(config)
    rankings = [r for r in read_jsonl(config.rankings_path) if in_scope(r, config, messages)]
    groups = defaultdict(list)
    for record in rankings:
        groups[record["dataset"], record["split"], record["setting"], record["retriever"]].append(record)
    for version in versions:
        path = config.judgments_path(config.judge_model, version)
        judgments = latest_judgments(path)
        if not judgments:
            print(f"[{version}] no judgments in {path}: skipped.")
            continue
        out = config.judge_dir(config.judge_model) / f"metrics_{config.run_name(version)}"
        out.mkdir(parents=True, exist_ok=True)
        results, rows, message_rows, coverage = {}, [], [], {}
        for (dataset, split, setting, retriever), records in sorted(groups.items()):
            means, per_message = evaluate_group(records, judgments, config)
            results.setdefault(dataset, {}).setdefault(split, {}).setdefault(setting, {})[retriever] = means
            pairs = [(r["message_id"], e["id"]) for r in records for e in r["ranking"][:config.eval_k]]
            coverage[f"{dataset}/{split}/{setting}/{retriever}"] = {
                "pairs": len(pairs), "judged": sum(p in judgments for p in pairs),
                "rankings_shorter_than_eval_k": sum(len(r["ranking"]) < config.eval_k for r in records)}
            for metric in METRICS:
                for k, value in means[metric].items():
                    rows.append({"dataset": dataset, "split": split, "setting": setting, "retriever": retriever,
                                 "metric": metric, "k": k, "value": value, "messages": len(records)})
            for message, values in per_message.items():
                message_rows.append({"dataset": dataset, "split": split, "setting": setting,
                                     "retriever": retriever, "message_id": message, **values})
        missing = sum(c["pairs"] - c["judged"] for c in coverage.values())
        write_json(out / "summary.json", {
            "generated_at": datetime.now(timezone.utc).isoformat(), "judge_model": config.judge_model,
            "version": version, "prompt_sha256": next(iter(judgments.values())).get("prompt_sha256"),
            "judges": config.judges, "eval_k": config.eval_k, "retrievers": list(config.retrievers),
            "settings": list(config.settings or SETTINGS), "messages_per_split": config.messages_per_split,
            "relevant": f"mean rating >= 1 (sum of the {config.judges} rating(s) >= {config.relevant_level})",
            "metrics": {"cr": "mean ragas ContextRelevance score (0-1) of the top-k passages",
                        "precision": "ranx precision@k (binary: relevant as above)",
                        "ndcg": "ranx ndcg@k, gain = sum of the ratings, qrels pooled per message"},
            "unjudged_pairs": missing, "coverage": coverage, "results": results})
        _write_csv(out / "metrics.csv", rows)
        _write_csv(out / "per_message.csv", message_rows)
        (out / "context_relevance.tex").write_text(latex_table(results, config, version), encoding="utf-8")
        for dataset, splits in results.items():
            for split, values in splits.items():
                plot_cr_at_k(values, dataset, split, config, out / f"cr_at_k_{dataset}_{split}")
        print(f"[{version}] metrics in {out} ({missing} retrieved pairs without a valid judgment)")


def _write_csv(path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cell(value, best) -> str:
    if value is None:
        return "--"
    text = f"{value:.3f}"
    return f"\\textbf{{{text}}}" if best is not None and round(value, 3) == round(best, 3) else text


def latex_table(results: dict, config: RelevanceConfig, version: str, split: str = "test") -> str:
    """CR@k and nDCG@k on the split, rows = setting x retriever, best per dataset and column in bold."""
    columns = [(metric, k) for metric in ("cr", "ndcg") for k in TABLE_KS if k <= config.eval_k]
    header = " & ".join(f"{METRIC_NAMES[m]}@{k}" for m, k in columns)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             (r"\caption{Context relevance of the retrieved passages (" + split + r" split; judge: "
              + config.judge_model.replace("_", r"\_") + ", " + version + r" ContextRelevance prompts of RAGAS, "
              r"one rating per passage). CR@k: mean RAGAS score (0--1) of the top-$k$ passages; nDCG@k: "
              r"graded relevance = judge rating (0--2), judgments pooled per message. Chunks "
              r"(all): paragraphs of the whole document base; Chunks (cards): only the paragraphs the cards were "
              r"made from; Cards: the evidence of the cards. + EDOS query: the EDOS category predicted by the "
              r"classifier and its definition are added to the query; + EDOS filter: only the cards of the "
              r"predicted category (or their paragraphs)"
              + (r"; (gold): gold EDOS category" if config.gold else "")
              + r". Retrievers: exact cosine search with Qwen3-Embedding-8B or BGE-M3, no reranking. "
              r"Best value per dataset in bold.}"),
             r"\label{tab:context-relevance}",
             r"\begin{tabular}{ll" + "c" * len(columns) + "}", r"\toprule",
             r"\textbf{Setting} & \textbf{Retriever} & " + header + r" \\"]
    for dataset in config.datasets:
        rows = results.get(dataset, {}).get(split)
        if not rows:
            continue
        best = {(m, k): max((rows[s][r][m][k] for s in rows for r in rows[s] if rows[s][r][m][k] is not None),
                            default=None) for m, k in columns}
        lines += [r"\midrule", rf"\multicolumn{{{2 + len(columns)}}}{{l}}{{\textit{{{DATASET_NAMES[dataset]}}}}} \\"]
        for setting in settings_for(dataset, config.gold):
            if setting not in rows:
                continue
            for retriever in config.retrievers:
                if retriever not in rows[setting]:
                    continue
                cells = " & ".join(_cell(rows[setting][retriever][m][k], best[m, k]) for m, k in columns)
                lines.append(f"{setting_name(setting)} & {RETRIEVER_NAMES[retriever]} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def plot_cr_at_k(values: dict, dataset: str, split: str, config: RelevanceConfig, stem) -> None:
    """One panel per retriever, CR@k against k; colour = pool, solid / dashed / dotted = no / predicted
    / gold EDOS label."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = list(range(1, config.eval_k + 1))
    panels = len(config.retrievers)
    figure, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 3.4), sharey=True, squeeze=False)
    axes = axes[0]
    for axis, retriever in zip(axes, config.retrievers):
        for setting in settings_for(dataset, config.gold):
            base = setting.removesuffix(GOLD_SUFFIX)
            if setting not in values or retriever not in values[setting]:
                continue
            pool = LABEL_PAIRS.get(base, base)
            style = ":" if setting.endswith(GOLD_SUFFIX) else "--" if base in LABEL_SETTINGS else "-"
            series = [values[setting][retriever]["cr"][k] for k in ks]
            axis.plot(ks, series, linestyle=style, linewidth=2, color=POOL_COLOURS[pool],
                      marker=POOL_MARKERS[pool], markersize=5, label=setting_name(setting))
        axis.set_title(RETRIEVER_NAMES[retriever], fontsize=10)
        axis.set_xlabel("k")
        axis.set_xticks(ks)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("CR@k")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    figure.suptitle(f"{DATASET_NAMES[dataset]} ({split})", fontsize=11)
    figure.tight_layout(rect=(0, 0.12 if len(labels) > 6 else 0.1, 1, 1))
    for suffix in (".pdf", ".png"):
        figure.savefig(f"{stem}{suffix}", dpi=200, bbox_inches="tight")
    plt.close(figure)
