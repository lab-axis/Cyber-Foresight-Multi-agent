"""Source support of every cited passage in the 21 strategic reports (no inference).

Results/Stage7/report_passage_check/passages.csv lists the 369 cited passages with the records they cite, the
verdict under rubric.md, a quotation from a cited record and, where a passage was corrected, the new wording.
This module checks the table against the Stage 3 and Stage 6 artifacts, applies the corrections to the reports
(corrected_reports.md) and summarizes the verdicts (summary.json). The archived reports are not changed.

Run from Multi-Agent:
  py -3 -m Stage7.report_passage_check
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from Stage1.cases import MAIN_STAGE1_CASES
from Stage7.loaders import load_json, load_main_case_bundles
from Stage7.schema import GroundingVerdict


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Multi-Agent" / "Results"
OUTPUT = RESULTS / "Stage7" / "report_passage_check"
VERSION = "report-passage-check-v1"
CITATION = re.compile(r"\[EVIDENCE:([^\]]+)\]")
DIRECT = GroundingVerdict.DIRECT_SUPPORT.value

Key = tuple[str, str]  # case, scenario


def one_line(text: str) -> str:
    return " ".join(text.split())


def load_passages() -> list[dict[str, str]]:
    # read_text also normalizes the line ends of a Windows checkout inside the quoted passages
    return list(csv.DictReader((OUTPUT / "passages.csv").read_text(encoding="utf-8").splitlines(keepends=True)))


def load_reports() -> tuple[dict[Key, dict[str, Any]], dict[Key, dict[str, str]]]:
    """Return the 21 archived syntheses and the evidence records that were available to each of them."""
    syntheses: dict[Key, dict[str, Any]] = {}
    records: dict[Key, dict[str, str]] = {}
    for bundle in load_main_case_bundles(ROOT):
        for synthesis in bundle.syntheses:
            syntheses[bundle.case_id, synthesis["scenario_id"]] = synthesis
        for decision_object in bundle.contextual_objects:
            records[bundle.case_id, decision_object["scenario_id"]] = {
                record["evidence_id"]: record["content"] for record in decision_object["evaluation_evidence_records"]
            }
    if len(syntheses) != 21 or set(syntheses) != set(records):
        raise ValueError("Expected 21 reports with their evidence records")
    return syntheses, records


def needs_correction(row: dict[str, str]) -> bool:
    return row["verdict"] != DIRECT or row["semantic_audit_verdict"] not in ("", DIRECT)


def check_passages(rows: list[dict[str, str]], reports: dict[Key, str], records: dict[Key, dict[str, str]]) -> None:
    """Check that the table is complete and that every quotation and citation is where the table says."""
    remaining = dict(reports)
    for row in rows:
        key, name = (row["case_id"], row["scenario_id"]), row["passage_id"]
        GroundingVerdict(row["verdict"])
        if reports[key].count(row["passage"]) != 1:
            raise ValueError(f"{name}: the passage does not occur exactly once in its report")
        remaining[key] = remaining[key].replace(row["passage"], "")
        cited = list(dict.fromkeys(CITATION.findall(row["passage"])))
        if cited != row["evidence_ids"].split(";") or not set(cited) <= records[key].keys():
            raise ValueError(f"{name}: a listed or cited record does not resolve")
        quotation = one_line(row["quotation"])
        if not quotation or not any(quotation in one_line(records[key][record]) for record in cited):
            raise ValueError(f"{name}: the quotation does not occur in a cited record")
        if not (needs_correction(row) == bool(row["corrected_passage"]) == bool(row["correction_type"])):
            raise ValueError(f"{name}: verdict and correction do not match")
        if row["corrected_passage"]:
            kept = set(CITATION.findall(row["corrected_passage"]))
            if not set(cited) <= kept <= records[key].keys():
                raise ValueError(f"{name}: the corrected passage drops or adds an unknown citation")
    if any(CITATION.search(text) for text in remaining.values()):
        raise ValueError("A cited passage is missing from the table")


def check_semantic_audit(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Match the final-report items of the earlier semantic audit with the table."""
    audit = load_json(RESULTS / "Stage7" / "external_reference_comparison" / "original_70_audit.json")
    if len(rows) != audit["population_by_layer"]["Stage6"]:
        raise ValueError("The table and the population of the semantic audit differ in size")
    by_id = {row["audit_id"]: row for row in rows}
    sample = []
    for item in audit["audit_items"]:
        if item["source_layer"] != "final_report_cited_sentence":
            continue
        row = by_id[item["audit_id"]]
        statement = CITATION.sub("", row["passage"]).strip(" -*#\t")
        if statement != item["statement"] or row["semantic_audit_verdict"] != item["verdict"]["verdict"]:
            raise ValueError(f"{row['passage_id']}: the table differs from the semantic audit")
        sample.append({"passage_id": row["passage_id"], "semantic_audit": row["semantic_audit_verdict"],
                       "verdict": row["verdict"]})
    if len(sample) != sum(bool(row["semantic_audit_verdict"]) for row in rows):
        raise ValueError("The table lists an audit verdict that the semantic audit does not contain")
    return sample


def corrected_edition(
    rows: list[dict[str, str]], reports: dict[Key, str], clarifications: dict[str, dict[str, str]]
) -> dict[Key, str]:
    """Apply the corrected passages and the clarified time references to the archived reports."""
    edition = dict(reports)
    changes = [((row["case_id"], row["scenario_id"]), row["passage"], row["corrected_passage"])
               for row in rows if row["corrected_passage"]]
    changes += [(tuple(name.split("/")), change["archived"], change["clarified"])
                for name, change in clarifications.items()]
    for key, archived, corrected in changes:
        if edition[key].count(archived) != 1:
            raise ValueError(f"Cannot place a corrected passage in {key}")
        edition[key] = edition[key].replace(archived, corrected)
    return edition


def edition_text(rows: list[dict[str, str]], edition: dict[Key, str]) -> str:
    titles = {case.case_id: f"{case.threat} - {case.pmt}" for case in MAIN_STAGE1_CASES}
    parts = [
        "# Corrected edition of the 21 strategic reports\n\n"
        "The archived reports in `Results/Stage6/artifacts` are unchanged. In this edition, "
        f"{sum(bool(row['corrected_passage']) for row in rows)} cited passages carry the source-bounded wording listed "
        "in `passages.csv`, and three uncited sentences name the time window to which they refer "
        "(`time_frame_clarifications.json`). Recommendations, stances and decision traces are those of the archived "
        "reports."
    ]
    for key in dict.fromkeys((row["case_id"], row["scenario_id"]) for row in rows):
        heading = f"{titles[key[0]]}, {key[1].split('__')[0]}"
        parts.append(f"<!-- report: {'/'.join(key)} -->\n## {heading}\n\n{edition[key].strip()}")
    return "\n\n".join(parts) + "\n"


def cryptography_input_direction(syntheses: dict[Key, dict[str, Any]]) -> dict[str, Any]:
    """First and last value of the 36-month cryptography publication input behind the three clarified sentences."""
    history = []
    with (RESULTS / "Stage0" / "Forecast" / "historical_node_features.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["node_id"] == "PMT_CRYPTOGRAPHY" and row["feature_name"] == "NoP" and row["available"]:
                history.append((row["timestamp"], row["value_z"]))
    first, last = sorted(history)[-36], max(history)
    forecast, = {synthesis["forecast_summary"]["pmt_state"]["direction"] for synthesis in syntheses.values()
                 if synthesis["candidate_action_id"] == "PMT_CRYPTOGRAPHY"}
    return {"first_month": first, "last_month": last, "forecast_direction": forecast}


def build() -> tuple[dict[str, Any], str]:
    rows = load_passages()
    syntheses, records = load_reports()
    reports = {key: synthesis["strategic_intelligence_report"] for key, synthesis in syntheses.items()}
    check_passages(rows, reports, records)
    sample = check_semantic_audit(rows)
    clarifications = load_json(OUTPUT / "time_frame_clarifications.json")
    edition = corrected_edition(rows, reports, clarifications)

    by_case: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        by_case[row["case_id"]][row["verdict"]] += 1
    corrected = [row for row in rows if row["corrected_passage"]]
    summary = {
        "version": VERSION,
        "reports": len(reports),
        "passages": len(rows),
        "cited_records": len({record for row in rows for record in row["evidence_ids"].split(";")}),
        "citation_mentions": sum(len(CITATION.findall(text)) for text in reports.values()),
        "citation_mentions_resolved": sum(
            record in records[key] for key, text in reports.items() for record in CITATION.findall(text)),
        "reports_with_literal_recommendation_label": sum(
            syntheses[key]["decision_recommendation"] in text for key, text in reports.items()),
        "verdicts": Counter(row["verdict"] for row in rows),
        "verdicts_by_case": by_case,
        "semantic_audit_sample": {
            "passages": len(sample),
            "directly_supported": sum(item["verdict"] == DIRECT for item in sample),
            "directly_supported_in_both": sum(item["verdict"] == item["semantic_audit"] == DIRECT for item in sample),
            "items": sample,
        },
        "corrections": {
            "passages": len(corrected),
            "not_directly_supported": sum(row["verdict"] != DIRECT for row in corrected),
            "flagged_only_by_semantic_audit": sum(row["verdict"] == DIRECT for row in corrected),
            "by_type": Counter(row["correction_type"] for row in corrected),
            "by_case": Counter(row["case_id"] for row in corrected),
            "citations_added": sum(
                len(set(CITATION.findall(row["corrected_passage"])) - set(row["evidence_ids"].split(";")))
                for row in corrected),
        },
        "time_frame_clarifications": {
            "sentences": len(clarifications),
            "cryptography_publication_input": cryptography_input_direction(syntheses),
        },
    }
    return summary, edition_text(rows, edition)


def main() -> None:
    summary, edition = build()
    (OUTPUT / "corrected_reports.md").write_text(edition, encoding="utf-8", newline="\n")
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (OUTPUT / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
