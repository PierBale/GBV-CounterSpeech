"""One Excel per generator LLM for the linguistic analysis of the counterspeech: for each test message (EDOS and
MTCo, the 460 + 460 of test_messages_460.json) the hate speech and the counterspeech of zero-shot, RAG, Card-RAG and
EDOS + Card-RAG (k = 4), side by side.

  python linguistic_analysis_export.py
  python linguistic_analysis_export.py --generators qwen3-235b-a22b-2507 --k 4

Reads data/counterspeech_ablation/<generator>/generations.csv; writes data/linguistic_analysis/<generator>.xlsx with
a sheet "counterspeech" (one row per message) and a sheet "info" (which system is which column, how many rows).
The counterspeech text is generated_counter_speech as is: when the model did not answer in JSON
(response_format_valid False) it is the raw answer, which is the counterspeech itself.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment

ROOT = Path(__file__).resolve().parent.parent
ABLATION = ROOT / "data" / "counterspeech_ablation"
MESSAGES = ABLATION / "test_messages_460.json"
OUT = ROOT / "data" / "linguistic_analysis"
GENERATORS = ("qwen3-235b-a22b-2507", "gemma-4-26b-a4b", "qwen3.5-9b")
DATASETS = {"edos": "EDOS", "multiconan": "MTCo"}
SYSTEMS = {  # column name in the Excel -> system in generations.csv ({k}: retrieved evidence)
    "Zero-shot": "k0",
    "RAG": "k{k}_paragraph",
    "Card-RAG": "k{k}_argument",
    "EDOS + Card-RAG": "k{k}_argument_edosR",
}


def export(generator: str, k: int, message_ids: dict) -> Path:
    systems = {name: system.format(k=k) for name, system in SYSTEMS.items()}
    generations = pd.read_csv(ABLATION / generator / "generations.csv", dtype={"id": str})
    generations = generations[generations.system.isin(systems.values())]
    rows = []
    for source, dataset in DATASETS.items():
        part = generations[(generations.source == source) & generations.id.isin(message_ids[source])]
        texts = part.pivot(index="id", columns="system", values="generated_counter_speech")
        messages = part.drop_duplicates("id").set_index("id")
        missing = set(message_ids[source]) - set(texts.index)
        assert not missing, f"{generator}: {len(missing)} {dataset} messages without generations"
        for message_id in message_ids[source]:  # the order of test_messages_460.json
            message = messages.loc[message_id]
            row = {"dataset": dataset, "message_id": message_id,
                   "EDOS label (gold)": message.edos_label if source == "edos" else None,
                   "EDOS label (predicted, used by EDOS + Card-RAG)": message.predicted_edos_label,
                   "hate speech": message.hateful_message}
            for name, system in systems.items():
                text = texts.loc[message_id, system]
                assert isinstance(text, str) and text.strip(), f"{generator} {system} {message_id}: no counterspeech"
                row[name] = text.strip()
            rows.append(row)
    table = pd.DataFrame(rows)
    info = pd.DataFrame([
        {"field": "generator", "value": generations.generation_model.iloc[0]},
        {"field": "messages", "value": ", ".join(f"{d}: {(table.dataset == d).sum()}" for d in DATASETS.values())},
        {"field": "source", "value": f"data/counterspeech_ablation/{generator}/generations.csv, "
                                     f"messages of {MESSAGES.relative_to(ROOT).as_posix()}"},
        *[{"field": name, "value": f"system {system}"} for name, system in systems.items()],
    ])

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{generator}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="counterspeech", index=False)
        info.to_excel(writer, sheet_name="info", index=False)
        sheet = writer.sheets["counterspeech"]
        widths = {"dataset": 9, "message_id": 26, "EDOS label (gold)": 22,
                  "EDOS label (predicted, used by EDOS + Card-RAG)": 22, "hate speech": 50}
        for index, column in enumerate(table.columns):
            letter = sheet.cell(row=1, column=index + 1).column_letter
            sheet.column_dimensions[letter].width = widths.get(column, 60)
        wrap = Alignment(wrap_text=True, vertical="top")
        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = wrap
        sheet.freeze_panes = "F2"  # header and the message columns stay visible
        sheet.auto_filter.ref = sheet.dimensions
        writer.sheets["info"].column_dimensions["B"].width = 100
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generators", nargs="+", default=list(GENERATORS))
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    message_ids = json.loads(MESSAGES.read_text(encoding="utf-8"))["message_ids"]
    for generator in args.generators:
        path = export(generator, args.k, message_ids)
        print(f"{generator}: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
