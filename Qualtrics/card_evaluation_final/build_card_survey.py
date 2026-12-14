"""Populate the card-evaluation draft using all 165 GPT cards.

Run with Python's standard library: python3 Qualtrics/card_evaluation_final/build_card_survey.py
Each label has a Qualtrics randomizer showing all 15 card blocks. A card's
instruction, three required ratings, and optional comment stay together.
Internal QuestionIDs use QID<n>; question/export labels use the original card_id.
"""

import copy
import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMPLATE = HERE / "Draft_Card_Evaluation.qsf"
SOURCE = ROOT / (
    "data/card_creation_comparison_edos_v2_words_clean_v4_20261104/generation/"
    "gpt-6.1-sol__qwen3-embedding-8b__qwen3-reranker-8b__top15__prompt-v4/cards.jsonl"
)
OUTPUT = HERE / "Card_Evaluation_GPT_6_1_Sol_Top15.qsf"
QUESTION_MAP = HERE / "card_evaluation_question_map.csv"
EXPECTED_LABELS = ("1.1", "1.2", "2.1", "2.2", "2.3", "3.1", "3.2", "3.3", "3.4", "4.1", "4.2")
ITEM_TEMPLATES = (
    ("instruction", "QID21"),
    ("context_relevance", "QID32"),
    ("faithfulness", "QID33"),
    ("answer_relevance", "QID34"),
    ("comment", "QID4"),
)


def load_cards():
    cards = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({card["card_id"] for card in cards}) != len(cards):
        raise ValueError("Source contains duplicate card IDs")
    groups = defaultdict(list)
    definitions = {}
    for card in cards:
        label = card["primary_edos_label"]
        code = label.split()[0]
        for value in (card["card_id"], label, card["edos_definition"], card["evidence"], card["chunk"]["text"]):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Missing card content")
        if definitions.setdefault(code, (label, card["edos_definition"])) != (label, card["edos_definition"]):
            raise ValueError(f"Inconsistent label/definition: {code}")
        groups[code].append(card)
    if Counter({code: len(group) for code, group in groups.items()}) != Counter(dict.fromkeys(EXPECTED_LABELS, 15)):
        raise ValueError("Expected exactly 15 cards for each of the 11 EDOS labels")
    return groups


def render_paragraph(text):
    """Keep section headings and source tables, omitting the leading Section: marker.

    Escape prose, restoring only the simple formatting present in the corpus.
    Numeric colspan is the only supported source attribute.
    """
    text = text.removeprefix("Section: ")
    parts = re.split(r"(<table\b.*?</table>)", text, flags=re.S | re.I)
    rendered = []
    safe_markup = r'&lt;(/?(?:table|thead|tbody|tr|th|td|br|sup|sub|strong)(?:\s+colspan="[0-9]+")?\s*/?)&gt;'
    for part in parts:
        escaped = html.escape(part, quote=False)
        escaped = re.sub(safe_markup, r"<\1>", escaped, flags=re.I)
        if part.lower().startswith("<table"):
            escaped = escaped.replace("<table>", '<table style="border-collapse: collapse; width: 100%">')
            escaped = re.sub(r"<(th|td)([^>]*)>", r'<\1\2 style="border: 1px solid #ccc; padding: 6px; text-align: left">', escaped)
            rendered.append(f'<div style="overflow-x: auto">{escaped}</div>')
        elif part:
            rendered.append(f'<div style="white-space: pre-wrap">{escaped}</div>')
    return "".join(rendered)


def render_rating(card, original_text, dimension):
    prompt = re.search(r"<strong>How relevant\b.*\Z", original_text, flags=re.S)
    if not prompt:
        raise ValueError(f"Missing template rating prompt: {dimension}")
    label = (
        f'<p><strong>EDOS Label</strong></p><p><strong>{html.escape(card["primary_edos_label"])}</strong>'
        f' – {html.escape(card["edos_definition"])}</p>'
    )
    paragraph = f'<p><strong>Paragraph</strong></p>{render_paragraph(card["chunk"]["text"])}'
    argument = (
        '<p><strong>Argument</strong></p>'
        f'<div style="white-space: pre-wrap">{html.escape(card["evidence"], quote=False)}</div>'
    )
    if dimension == "context_relevance":
        content = label + "<br>" + paragraph
    elif dimension == "faithfulness":
        content = "<hr><br>" + paragraph + "<br>" + argument
    elif dimension == "answer_relevance":
        content = "<hr><br>" + label + "<br>" + argument
    else:
        raise ValueError(f"Unknown rating dimension: {dimension}")
    return content + "<br>" + prompt[0]


def build_survey():
    groups = load_cards()
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    survey = copy.deepcopy(template)
    originals = {e["PrimaryAttribute"]: e for e in template["SurveyElements"] if e["Element"] == "SQ"}
    elements = {e["Element"]: e for e in survey["SurveyElements"] if e["Element"] != "SQ"}
    draft_blocks = elements["BL"]["Payload"]

    def block_containing(qid):
        return next(block for block in draft_blocks.values() if any(
            entry.get("QuestionID") == qid for entry in block["BlockElements"]))

    questions = [copy.deepcopy(originals[qid]) for qid in ("QID3", "QID31", "QID7")]
    blocks, flow, mapping = {}, [], []
    next_qid = max(int(qid[3:]) for qid in originals) + 1
    next_flow_id = 2

    def flow_id():
        nonlocal next_flow_id
        value = f"FL_{next_flow_id}"
        next_flow_id += 1
        return value

    def add_block(block):
        blocks[str(len(blocks))] = block
        return {"ID": block["ID"], "Type": "Block" if block["Type"] == "Default" else "Standard", "FlowID": flow_id()}

    for qid in ("QID3", "QID7"):
        flow.append(add_block(copy.deepcopy(block_containing(qid))))

    item_block = block_containing("QID32")
    for code in EXPECTED_LABELS:
        # All 15 blocks are displayed once, in a fresh order for each respondent.
        randomizer = {"Type": "BlockRandomizer", "FlowID": flow_id(), "SubSet": 15, "EvenPresentation": False, "Flow": []}
        for card in groups[code]:
            card_id = card["card_id"]
            block = copy.deepcopy(item_block)
            block.update(
                Type="Default" if not mapping else "Standard",
                ID=f'BL_{card_id.removeprefix("card_")}',
                Description=f'{card["primary_edos_label"]} | {card_id}',
                BlockElements=[],
            )
            row = {"card_id": card_id, "primary_edos_label": card["primary_edos_label"],
                   "block_id": block["ID"], "label_randomizer_flow_id": randomizer["FlowID"],
                   "chunk_id": card["chunk"]["chunk_id"], "reranker_rank": card["retrieval"]["reranker_rank"]}
            for dimension, original_id in ITEM_TEMPLATES:
                question = copy.deepcopy(originals[original_id])
                qid = f"QID{next_qid}"
                next_qid += 1
                # The card instruction carries the exact card_id. Its rating and
                # comment labels add a suffix so every export column is unique.
                tag = card_id if dimension == "instruction" else f"{card_id}_{dimension}"
                question.update(PrimaryAttribute=qid, SecondaryAttribute=tag)
                payload = question["Payload"]
                payload.update(QuestionID=qid, DataExportTag=tag, QuestionDescription=tag)
                if dimension in ("context_relevance", "faithfulness", "answer_relevance"):
                    payload["QuestionText"] = render_rating(card, payload["QuestionText"], dimension)
                questions.append(question)
                block["BlockElements"].append({"Type": "Question", "QuestionID": qid})
                row[f"{dimension}_question_id"] = qid
                row[f"{dimension}_export_tag"] = tag
            node = add_block(block)
            randomizer["Flow"].append(node)
            row["block_flow_id"] = node["FlowID"]
            mapping.append(row)
        flow.append(randomizer)

    questions.append(copy.deepcopy(originals["QID26"]))
    flow.append(add_block(copy.deepcopy(block_containing("QID26"))))
    trash = next(block for block in draft_blocks.values() if block["Type"] == "Trash")
    blocks[str(len(blocks))] = copy.deepcopy(trash)
    elements["BL"]["Payload"] = blocks
    elements["FL"]["Payload"].update(Flow=flow, Properties={"Count": next_flow_id - 1})
    elements["QC"]["SecondaryAttribute"] = str(len(questions))
    survey["SurveyEntry"]["SurveyName"] = "Card Evaluation – GPT 6.1 Sol – Top 15 per EDOS label"
    survey["SurveyElements"] = [e for e in survey["SurveyElements"] if e["Element"] != "SQ"] + questions
    validate_survey(survey, mapping, groups, originals)
    return survey, mapping


def validate_survey(survey, mapping, groups, originals):
    """Check coverage, routing, exact content, and preserved response settings."""
    elements = {e["Element"]: e for e in survey["SurveyElements"] if e["Element"] != "SQ"}
    questions = {e["PrimaryAttribute"]: e["Payload"] for e in survey["SurveyElements"] if e["Element"] == "SQ"}
    blocks = {block["ID"]: block for block in elements["BL"]["Payload"].values()}
    flow = elements["FL"]["Payload"]["Flow"]
    cards = {card["card_id"]: card for group in groups.values() for card in group}
    assert len(mapping) == len(cards) == 165
    assert {row["card_id"] for row in mapping} == set(cards)
    assert len(questions) == 829 == int(elements["QC"]["SecondaryAttribute"])
    assert len({q["DataExportTag"] for q in questions.values()}) == len(questions)
    refs = [entry["QuestionID"] for block in blocks.values() for entry in block["BlockElements"]]
    assert len(refs) == len(set(refs)) == len(questions)
    assert set(refs) == set(questions)
    assert all(re.fullmatch(r"QID[0-9]+", qid) and q["QuestionID"] == qid for qid, q in questions.items())
    for qid in ("QID3", "QID31", "QID7", "QID26"):
        assert questions[qid] == originals[qid]["Payload"]
    assert [entry["QuestionID"] for entry in blocks[flow[0]["ID"]]["BlockElements"]] == ["QID3", "QID31"]
    assert [entry["QuestionID"] for entry in blocks[flow[1]["ID"]]["BlockElements"]] == ["QID7"]
    assert [entry["QuestionID"] for entry in blocks[flow[-1]["ID"]]["BlockElements"]] == ["QID26"]
    assert len(flow[2:-1]) == 11
    all_nodes = [elements["FL"]["Payload"], *flow]
    routed_blocks = [flow[0]["ID"], flow[1]["ID"], flow[-1]["ID"]]
    for code, node in zip(EXPECTED_LABELS, flow[2:-1]):
        assert node["Type"] == "BlockRandomizer" and node["SubSet"] == len(node["Flow"]) == 15
        assert node["EvenPresentation"] is False
        routed = [blocks[child["ID"]] for child in node["Flow"]]
        assert all(block["Description"].split()[0] == code for block in routed)
        assert {block["Description"].split(" | ")[1] for block in routed} == {card["card_id"] for card in groups[code]}
        routed_blocks.extend(block["ID"] for block in routed)
        all_nodes.extend(node["Flow"])
    assert len(routed_blocks) == len(set(routed_blocks))
    assert set(routed_blocks) == {bid for bid, block in blocks.items() if block["Type"] != "Trash"}
    assert len(all_nodes) == len({node["FlowID"] for node in all_nodes}) == elements["FL"]["Payload"]["Properties"]["Count"]
    for row in mapping:
        card = cards[row["card_id"]]
        block = blocks[row["block_id"]]
        assert block["Options"]["RandomizeQuestions"] == "false"
        assert [entry["QuestionID"] for entry in block["BlockElements"]] == [row[f"{dimension}_question_id"] for dimension, _ in ITEM_TEMPLATES]
        for dimension, template_id in ITEM_TEMPLATES:
            question = questions[row[f"{dimension}_question_id"]]
            original = originals[template_id]["Payload"]
            assert question["DataExportTag"] == row[f"{dimension}_export_tag"]
            # The only payload changes are identity and the three texts.
            unchanged = set(original) - {"QuestionID", "DataExportTag", "QuestionDescription", "QuestionText"}
            assert all(question[key] == original[key] for key in unchanged)
            if dimension in ("instruction", "comment"):
                assert question["QuestionText"] == original["QuestionText"]
            else:
                assert question["Validation"]["Settings"]["ForceResponse"] == "ON"
                assert question["QuestionText"] == render_rating(card, original["QuestionText"], dimension)
                if dimension != "faithfulness":
                    assert html.escape(card["primary_edos_label"]) in question["QuestionText"]
                    assert html.escape(card["edos_definition"]) in question["QuestionText"]
                if dimension != "answer_relevance":
                    assert render_paragraph(card["chunk"]["text"]) in question["QuestionText"]
                if dimension != "context_relevance":
                    assert html.escape(card["evidence"], quote=False) in question["QuestionText"]
        assert questions[row["comment_question_id"]]["Validation"]["Settings"]["ForceResponse"] == "OFF"


def main():
    survey, mapping = build_survey()
    OUTPUT.write_text(json.dumps(survey, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Verify the serialized QSF as well as the in-memory survey.
    assert json.loads(OUTPUT.read_text(encoding="utf-8")) == survey
    with QUESTION_MAP.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mapping[0]))
        writer.writeheader()
        writer.writerows(mapping)
    print(f"Created {OUTPUT.relative_to(ROOT)}")
    print("Validated: 165 cards; 11 ordered label randomizers; 495 required ratings;")
    print("165 optional card comments; 1 optional final comment; template introduction retained.")
    print(f"Question-ID mapping: {QUESTION_MAP.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
