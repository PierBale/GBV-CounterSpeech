"""One Qualtrics survey (.qsf) per annotation file: 10 Prolific studies and 2 internal studies.

Reads the template qualtrics_template/CSEval.qsf (welcome and consent, Prolific ID, guidelines, one
example item, Prolific completion code) and annotation_master.xlsx (built by build_annotation_files.ipynb:
the items of each file, with their position). For every file it writes a survey with the template's
introduction and one block per item, a copy of the example item block (hate speech and counterspeech,
relevance, coherence, aggressiveness, suitableness, optional comment) with the item's texts.

- Blind: the respondent sees only the texts; questions are tagged with the item code (CS001_REL, ...),
  which annotation_master.xlsx maps to dataset and system.
- Order: the item blocks sit in Qualtrics randomizers that show them in a fresh order to every respondent
  (in the flow they are in the order of the file).
- Prolific attention checks: 2 instructed-response questions ("select 2"), evenly spaced: the items are
  split into 3 consecutive groups of the file order (one randomizer each) with a check between groups,
  i.e. after the 5th and 11th item of 16. Expected answers in qualtrics/attention_checks.csv.
- Back button on (the template has it off); the template's custom CSS is kept, and also written to
  qualtrics/custom.css to paste by hand if Qualtrics drops it on import.
- Internal studies: no Prolific ID (an annotator code instead), no Prolific completion code, no Prolific
  sentence in the welcome text, and the expected duration scaled to the number of items.
- Expert internal studies (a campaign whose annotation_master.xlsx has an "internal" sheet: one row per item and
  annotator, e.g. cs_human_eval/no_edos with 5 expert annotators and 2 annotations per item): one survey per
  annotator, the items in the fixed order of the file (no Qualtrics randomizer: the file's order keeps the two
  counterspeech of a message apart), the reader role "a Gender-Based Violence expert" instead of "a bystander"
  (guidelines) and "someone" (welcome text), and "about 1 hour" as the expected duration.

Writes qualtrics/<study>/<file>.qsf, qualtrics/question_map.csv (survey, item, block, question ids and
export tags) and qualtrics/attention_checks.csv. Run from anywhere:  python cs_human_eval/build_qualtrics.py
Another campaign (a folder with its own annotation_master.xlsx, e.g. cs_human_eval/no_edos): add --campaign DIR;
its surveys go to DIR/qualtrics and are the same as the first campaign's (template, name, flow, attention
checks) except for the items.
"""

import copy
import csv
import html
import json
import argparse
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "qualtrics_template" / "CSEval.qsf"
STUDIES = ("prolific", "internal")

# Template questions
WELCOME, CONSENT, PROLIFIC_ID, GUIDELINES, COMPLETION = "QID15", "QID16", "QID17", "QID2", "QID18"
ITEM = (("PAIR", "QID3"), ("REL", "QID4"), ("COH", "QID5"), ("AGG", "QID6"), ("SUIT", "QID7"), ("COMM", "QID8"))
RATINGS = ("REL", "COH", "AGG", "SUIT")
MINUTES_PER_ITEM = 30 / 16  # the template's "about 30 minutes" is for the 16 items of a Prolific study
PROLIFIC_SENTENCE = "<p>We ask for your Prolific ID to match your survey to your Prolific submission.</p>"
DURATION = "The survey takes about 30 minutes."
ATTENTION_CHECKS = {"prolific": (2, 4), "internal": ()}  # expected answer of each check, 1-5 scale
ATTENTION_TEXT = ("<b>Please read carefully.</b> This question checks that you are paying attention: "
                  "select <b>{answer}</b> on the scale below.")
# Expert internal studies: the guidelines' reader role and the expected duration
BYSTANDER = "<strong>as a bystander who comes across the exchange</strong>"
EXPERT = "<strong>as a Gender-Based Violence expert who comes across the exchange</strong>"
EXPERT_DURATION = "The survey takes about 1 hour; you can stop and come back later from the same link and device."
WELCOME_READER = "from the perspective of someone who comes across the exchange online"
WELCOME_EXPERT = "from the perspective of a Gender-Based Violence expert who comes across the exchange online"
HS_BOX = '<p style="padding:8px;background:#f3f3f3;">'
CS_BOX = '<p style="padding:8px;background:#eef4fb;">'


def text_html(text: str) -> str:
    return html.escape(text.strip(), quote=False).replace("\n", "<br>")


def pair_text(template: str, hate_speech: str, counterspeech: str) -> str:
    """The template's pair question with the item's hate speech and counterspeech in the two boxes."""
    for box, text in ((HS_BOX, hate_speech), (CS_BOX, counterspeech)):
        pattern = re.escape(box) + r".*?</p>"
        if len(re.findall(pattern, template, flags=re.S)) != 1:
            raise ValueError(f"The template pair question must have exactly one box {box}")
        template = re.sub(pattern, lambda _: box + text_html(text) + "</p>", template, flags=re.S)
    return template


def duration(minutes: float) -> str:
    if minutes <= 90:
        return f"The survey takes about {5 * round(minutes / 5)} minutes."
    return (f"The survey takes about {round(minutes / 30) / 2:g} hours; you can stop and come back later "
            "from the same link and device.")


def build(template: dict, study: str, name: str, items: pd.DataFrame, title: str = "CSEval",
          expert: bool = False) -> tuple[dict, list[dict]]:
    """expert: an expert internal study (fixed item order, expert reader role, about 1 hour)."""
    assert not expert or study == "internal"
    survey = copy.deepcopy(template)
    originals = {e["PrimaryAttribute"]: e for e in template["SurveyElements"] if e["Element"] == "SQ"}
    elements = {e["Element"]: e for e in survey["SurveyElements"] if e["Element"] != "SQ"}
    template_blocks = list(elements["BL"]["Payload"].values())

    def block_of(qid):
        return next(b for b in template_blocks if any(e.get("QuestionID") == qid for e in b["BlockElements"]))

    blocks, flow, questions, mapping = {}, [], [], []
    next_flow = iter(range(2, 10_000))
    next_qid = iter(range(max(int(q[3:]) for q in originals) + 1, 100_000))

    def add_block(block):
        blocks[str(len(blocks) + 1)] = block
        return {"ID": block["ID"], "Type": "Standard", "FlowID": f"FL_{next(next_flow)}"}

    # Introduction
    welcome = copy.deepcopy(originals[WELCOME])
    if study == "internal":
        text = welcome["Payload"]["QuestionText"]
        assert PROLIFIC_SENTENCE in text and DURATION in text, "template welcome text changed"
        welcome["Payload"]["QuestionText"] = (text.replace(PROLIFIC_SENTENCE, "").replace(
            DURATION, EXPERT_DURATION if expert else duration(len(items) * MINUTES_PER_ITEM)))
        if expert:
            assert text.count(WELCOME_READER) == 1, "template welcome text changed"
            welcome["Payload"]["QuestionText"] = welcome["Payload"]["QuestionText"].replace(WELCOME_READER, WELCOME_EXPERT)
    questions += [welcome, copy.deepcopy(originals[CONSENT])]
    flow.append(add_block(copy.deepcopy(block_of(WELCOME))))
    identity = copy.deepcopy(originals[PROLIFIC_ID])
    if study == "internal":
        identity["Payload"].update(QuestionText="<strong>Enter your annotator code</strong>",
                                   DataExportTag="ANNOTATOR_ID", QuestionDescription="Annotator code")
        identity["SecondaryAttribute"] = "Annotator code"
    questions.append(identity)
    id_block = copy.deepcopy(block_of(PROLIFIC_ID))
    if study == "internal":
        id_block["Description"] = "Annotator code"
    flow.append(add_block(id_block))
    guidelines = copy.deepcopy(originals[GUIDELINES])
    if expert:
        text = guidelines["Payload"]["QuestionText"]
        assert text.count(BYSTANDER) == 1, "template guidelines changed"
        guidelines["Payload"]["QuestionText"] = text.replace(BYSTANDER, EXPERT)
    questions.append(guidelines)
    flow.append(add_block(copy.deepcopy(block_of(GUIDELINES))))

    # Items: all shown, in a fresh order for every respondent (expert: in the order of the file); attention
    # checks between groups of items
    item_block = block_of(ITEM[0][1])
    checks = ATTENTION_CHECKS[study]
    bounds = [round(i * len(items) / (len(checks) + 1)) for i in range(len(checks) + 2)]
    randomizers, attention = [], []
    for position, item in enumerate(items.itertuples()):
        if not expert and position in bounds[:-1]:
            if randomizers:  # an attention check before every group but the first
                number = len(randomizers)
                answer = checks[number - 1]
                question = copy.deepcopy(originals[ITEM[1][1]])  # the relevance scale, plain numbers
                qid, tag = f"QID{next(next_qid)}", f"ATTN_{number}"
                question["Payload"].update(QuestionID=qid, DataExportTag=tag, QuestionDescription=f"Attention check {number}",
                                           QuestionText=ATTENTION_TEXT.format(answer=answer),
                                           Choices={str(c): {"Display": str(c)} for c in range(1, 6)})
                question.update(PrimaryAttribute=qid, SecondaryAttribute=f"Attention check {number}")
                questions.append(question)
                check_block = copy.deepcopy(item_block)
                check_block.update(ID=f"BL_{study[0].upper()}{name.split('_')[-1]}ATTN{number}",
                                   Description=f"Attention check {number}",
                                   BlockElements=[{"Type": "Question", "QuestionID": qid}])
                flow.append(add_block(check_block))
                attention.append({"survey": name, "tag": tag, "qid": qid, "expected_answer": answer,
                                  "after_item": position, "block_id": check_block["ID"]})
            randomizer = {"Type": "BlockRandomizer", "FlowID": f"FL_{next(next_flow)}", "SubSet": 0,
                          "EvenPresentation": False, "Flow": []}
            randomizers.append(randomizer)
            flow.append(randomizer)
        block = copy.deepcopy(item_block)
        # alphanumeric block id, as Qualtrics makes them (e.g. BL_P01CS091)
        block.update(ID=f"BL_{study[0].upper()}{name.split('_')[-1]}{item.item_code}",
                     Description=f"Item {item.item_code}", BlockElements=[])
        row = {"survey": name, "study": study, "item_code": item.item_code, "position_in_file": item.position,
               "block_id": block["ID"]}
        for suffix, original in ITEM:
            question = copy.deepcopy(originals[original])
            qid = f"QID{next(next_qid)}"
            tag = f"{item.item_code}_{suffix}"
            payload = question["Payload"]
            if suffix == "PAIR":
                payload["QuestionText"] = pair_text(payload["QuestionText"], item.hateful_message, item.counterspeech)
            description = f"{item.item_code} {suffix}"
            payload.update(QuestionID=qid, DataExportTag=tag, QuestionDescription=description)
            question.update(PrimaryAttribute=qid, SecondaryAttribute=description)
            questions.append(question)
            block["BlockElements"].append({"Type": "Question", "QuestionID": qid})
            row[f"{suffix.lower()}_qid"], row[f"{suffix.lower()}_tag"] = qid, tag
        if expert:
            flow.append(add_block(block))
        else:
            randomizer["Flow"].append(add_block(block))
            randomizer["SubSet"] = len(randomizer["Flow"])  # show every block of the group
        mapping.append(row)

    # Prolific completion code
    if study == "prolific":
        questions.append(copy.deepcopy(originals[COMPLETION]))
        flow.append(add_block(copy.deepcopy(block_of(COMPLETION))))

    trash = next(b for b in template_blocks if b["Type"] == "Trash")
    blocks[str(len(blocks) + 1)] = copy.deepcopy(trash)
    elements["BL"]["Payload"] = blocks
    # flow nodes: the top level (with the item blocks, if expert) and the item blocks in the randomizers
    elements["FL"]["Payload"].update(Flow=flow, Properties={"Count": len(flow) + (0 if expert else len(items))})
    elements["QC"]["SecondaryAttribute"] = str(len(questions))
    survey["SurveyEntry"]["SurveyName"] = f"{title} - {study.capitalize()} {name.split('_')[-1]}"
    elements["SO"]["Payload"]["BackButton"] = "true"  # respondents can go back to the previous page
    survey["SurveyElements"] = [e for e in survey["SurveyElements"] if e["Element"] != "SQ"] + questions
    validate(survey, template, study, items, mapping, attention, expert)
    return survey, mapping, attention


def validate(survey: dict, template: dict, study: str, items: pd.DataFrame, mapping: list[dict],
             attention: list[dict], expert: bool = False) -> None:
    originals = {e["PrimaryAttribute"]: e["Payload"] for e in template["SurveyElements"] if e["Element"] == "SQ"}
    elements = {e["Element"]: e for e in survey["SurveyElements"] if e["Element"] != "SQ"}
    questions = {e["PrimaryAttribute"]: e["Payload"] for e in survey["SurveyElements"] if e["Element"] == "SQ"}
    blocks = {b["ID"]: b for b in elements["BL"]["Payload"].values()}
    flow = elements["FL"]["Payload"]["Flow"]
    fixed = 4 + (study == "prolific")  # welcome, consent, id, guidelines (+ Prolific completion code)
    checks = ATTENTION_CHECKS[study]
    assert elements["SO"]["Payload"]["BackButton"] == "true"
    assert elements["SO"]["Payload"]["CustomStyles"] == next(
        e for e in template["SurveyElements"] if e["Element"] == "SO")["Payload"]["CustomStyles"]
    assert len(questions) == int(elements["QC"]["SecondaryAttribute"]) == fixed + len(ITEM) * len(items) + len(checks)
    assert len({q["DataExportTag"] for q in questions.values()}) == len(questions)  # unique export tags
    refs = [e["QuestionID"] for b in blocks.values() for e in b["BlockElements"]]
    assert len(refs) == len(set(refs)) and set(refs) == set(questions)  # every question in exactly one block
    nodes = [elements["FL"]["Payload"], *flow, *[n for f in flow for n in f.get("Flow", [])]]
    assert len({n["FlowID"] for n in nodes}) == len(nodes) == elements["FL"]["Payload"]["Properties"]["Count"] + 1
    routed = [n["ID"] for n in nodes[1:] if "ID" in n]
    assert len(routed) == len(set(routed)) and set(routed) == {i for i, b in blocks.items() if b["Type"] != "Trash"}
    guidelines = questions[GUIDELINES]["QuestionText"]
    assert (EXPERT in guidelines and BYSTANDER not in guidelines) if expert else guidelines == originals[GUIDELINES]["QuestionText"]
    assert (EXPERT_DURATION in questions[WELCOME]["QuestionText"]) == expert
    assert (WELCOME_EXPERT in questions[WELCOME]["QuestionText"]) == expert
    assert (WELCOME_READER in questions[WELCOME]["QuestionText"]) == (not expert)
    randomizers = [f for f in flow if f["Type"] == "BlockRandomizer"]
    if expert:  # no randomizer: the item blocks in the flow, in the order of the file
        assert not randomizers and not checks and not attention
        assert [blocks[n["ID"]]["Description"] for n in flow[3:]] == [f"Item {c}" for c in items.item_code] \
            and len(mapping) == len(items)
        randomizers = [{"Flow": flow[3:]}]
    else:
        assert len(randomizers) == len(checks) + 1 and all(r["SubSet"] == len(r["Flow"]) > 0 for r in randomizers)
    sizes = [len(r["Flow"]) for r in randomizers]
    assert max(sizes) - min(sizes) <= 1 and sum(sizes) == len(items) == len(mapping)  # even groups
    assert [blocks[n["ID"]]["Description"] for r in randomizers for n in r["Flow"]] == \
        [f"Item {c}" for c in items.item_code]
    # flow: intro blocks, then randomizer, check, randomizer, ..., randomizer (then the completion code)
    body = flow[3:len(flow) - (study == "prolific")]
    assert [n["Type"] for n in body] == (["Standard"] * len(items) if expert else
                                         ["BlockRandomizer", "Standard"] * len(checks) + ["BlockRandomizer"])
    for number, (node, check) in enumerate(zip(body[1::2], attention), 1):
        assert blocks[node["ID"]]["Description"] == f"Attention check {number}" == f"Attention check {check['tag'][5:]}"
        question = questions[check["qid"]]
        assert check["expected_answer"] == checks[number - 1]
        assert f"select <b>{check['expected_answer']}</b>" in question["QuestionText"]
        assert list(question["Choices"]) == question["ChoiceOrder"] == [str(c) for c in range(1, 6)]
        assert question["Validation"]["Settings"]["ForceResponse"] == "ON"
        assert check["after_item"] == sum(sizes[:number])
    assert ("PROLIFIC_PID" in {q["DataExportTag"] for q in questions.values()}) == (study == "prolific")
    assert ("PROLIFIC_COMPLETION" in {q["DataExportTag"] for q in questions.values()}) == (study == "prolific")
    for row, item in zip(mapping, items.itertuples()):
        assert row["item_code"] == item.item_code
        for suffix, original in ITEM:
            question = questions[row[f"{suffix.lower()}_qid"]]
            unchanged = set(originals[original]) - {"QuestionID", "DataExportTag", "QuestionDescription", "QuestionText"}
            assert all(question[k] == originals[original][k] for k in unchanged)  # same scales and validation
            if suffix == "PAIR":
                assert HS_BOX + text_html(item.hateful_message) + "</p>" in question["QuestionText"]
                assert CS_BOX + text_html(item.counterspeech) + "</p>" in question["QuestionText"]
            else:
                assert question["QuestionText"] == originals[original]["QuestionText"]
            if suffix in RATINGS:
                assert question["Validation"]["Settings"]["ForceResponse"] == "ON"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", type=Path, default=HERE,
                        help="folder with annotation_master.xlsx (default: this folder, the first campaign)")
    campaign = parser.parse_args().campaign.resolve()
    master_path, out = campaign / "annotation_master.xlsx", campaign / "qualtrics"
    title = "CSEval"  # the same for every campaign: the surveys differ only in their items
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    sheets = pd.read_excel(master_path, sheet_name=None)
    master = sheets["items"]
    expert = "internal" in sheets  # expert internal study: one row per item and annotator
    files = {"prolific": master}
    files["internal"] = (sheets["internal"].merge(master.drop(columns=[c for c in master if c.startswith("internal_")]),
                                                  on="item_code", validate="many_to_one") if expert else master)
    rows, checks = [], []
    for study in STUDIES:
        for name, items in files[study].groupby(f"{study}_file"):
            items = items.sort_values(f"{study}_position").rename(columns={f"{study}_position": "position"})
            survey, mapping, attention = build(template, study, name, items, title, expert and study == "internal")
            path = out / study / f"{name}.qsf"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(survey, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            assert json.loads(path.read_text(encoding="utf-8")) == survey
            rows += mapping
            checks += attention
            print(f"{path.relative_to(campaign)}: {len(items)} items, {len(attention)} attention checks")
    with (out / "question_map.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{(out / 'question_map.csv').relative_to(campaign)}: {len(rows)} rows")
    with (out / "attention_checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    print(f"{(out / 'attention_checks.csv').relative_to(campaign)}: {len(checks)} rows")
    # The template's custom CSS (sticky hate speech / counterspeech box), also in every .qsf; Qualtrics may
    # drop it on import: paste this file in Look & feel > Style > Custom CSS.
    css = next(e for e in template["SurveyElements"] if e["Element"] == "SO")["Payload"]["CustomStyles"]["customCSS"]
    (out / "custom.css").write_text(css + "\n", encoding="utf-8")
    print(f"{(out / 'custom.css').relative_to(campaign)}: the custom CSS of the template")


if __name__ == "__main__":
    main()
