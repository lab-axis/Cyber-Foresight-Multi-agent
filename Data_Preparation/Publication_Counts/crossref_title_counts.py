"""Collect yearly numbers of publications from Crossref for threats and mitigation technologies (2021 to 2024).

Two counts are stored for each term.
  loose  : yearly totals of the query used for the frozen snapshot (query.title + query.bibliographic=security).
           Crossref also returns works that match a single word, so names of several words are overcounted.
  phrase : all results of the same period are read, and only works whose title matches the pattern below are counted.

Run from Data_Preparation/Publication_Counts:  python crossref_title_counts.py [--mailto ADDRESS]
Repeat the command after an interruption; finished terms are skipped. No API key is needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.crossref.org/works"
YEARS = (2021, 2022, 2023, 2024)
CUTOFF = "2024-12-31"
PERIOD = f"from-pub-date:{YEARS[0]}-01-01,until-pub-date:{YEARS[-1]}-12-31,until-created-date:{CUTOFF}"

# name: (loose query, candidate queries, title pattern). The patterns adapt the Scopus queries of the input data to titles.
TERMS = {
    "Session Hijacking": ("Session Hijacking", ["session hijacking", "cookie hijacking"],
                          r"\bsession[\s-]+hijack|\bcookie[\s-]+(?:hijack|poison)"),
    "Insider Threat": ("Insider Threat", ["insider threat"], r"\binsider[\s-]+threat"),
    "DNS Spoofing": ("DNS Spoofing", ["DNS spoofing", "DNS cache poisoning"], r"\bdns[\s-]+(?:spoof|cache[\s-]+poison)"),
    # Technologies of the seven main cases of Multi-Agent.
    "ANOMALY DETECTION": ("ANOMALY DETECTION", ["anomaly detection"], r"\banomaly[\s-]+detection"),
    "ACCESS CONTROL": ("ACCESS CONTROL", ["access control"], r"\baccess[\s-]+control"),
    # A title that only contains a web address is not about HTTPS.
    "HTTPS": ("HTTPS", ["HTTPS"], r"\bhttps\b(?!\s*:\s*/)"),
    "CRYPTOGRAPHY": ("CRYPTOGRAPHY", ["cryptography"], r"\bcryptograph"),
    # Only the abbreviations in capitals: IDs (identifiers) and IPs (intellectual property, addresses) are other words.
    "IDS/IPS": ("IDS/IPS", ["IDS/IPS"], r"(?-i:\bIDS\b|\bIPS\b)"),
    "NLP/LLM": ("NLP/LLM", ["NLP/LLM"], r"\bLLMs?\b|\bNLP\b"),
}


def get(session: requests.Session, params: dict) -> dict:
    for attempt in range(7):
        try:
            response = session.get(API, params=params, timeout=90)
            if response.status_code == 200:
                return response.json()["message"]
            if response.status_code == 404 and params.get("cursor", "*") != "*":
                raise CursorExpired  # Crossref drops a cursor after some minutes
            if response.status_code not in {429, 500, 502, 503, 504}:
                response.raise_for_status()
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(min(2 ** attempt, 60))
    raise RuntimeError(f"No answer from Crossref: {params}")


class CursorExpired(RuntimeError):
    pass


def ols_slope(counts: list[int]) -> float:
    x = [y - sum(YEARS) / len(YEARS) for y in YEARS]
    return sum(a * b for a, b in zip(x, counts)) / sum(a * a for a in x)


def loose_counts(session: requests.Session, query: str) -> dict:
    message = get(session, {"query.title": query, "query.bibliographic": "security", "filter": PERIOD,
                            "rows": 0, "facet": "published:100"})
    facet = message["facets"]["published"]["values"]
    return {str(y): int(facet.get(str(y), 0)) for y in YEARS}


def phrase_counts(session: requests.Session, queries: list[str], pattern: str) -> tuple[dict, list[dict], int]:
    regex, found, scanned = re.compile(pattern, re.I | re.S), {}, set()
    for query in queries:
        cursor, restarts = "*", 0
        while cursor:
            try:
                message = get(session, {"query.title": query, "query.bibliographic": "security", "filter": PERIOD,
                                        "rows": 1000, "cursor": cursor, "select": "DOI,title,published,created"})
            except CursorExpired:
                restarts += 1
                if restarts > 5:
                    raise
                print(f"    '{query}': the cursor expired, restarting this query ({restarts})", flush=True)
                cursor = "*"
                continue
            items = message["items"]
            for item in items:
                doi = item["DOI"].lower()
                scanned.add(doi)
                title = " ".join(re.sub(r"<[^>]+>", " ", " ".join(item.get("title") or [])).split())
                parts = ((item.get("published") or {}).get("date-parts") or [[None]])[0]
                if parts[0] in YEARS and regex.search(title):
                    found[doi] = {"doi": doi, "year": parts[0], "title": title,
                                  "created": (item.get("created") or {}).get("date-time", "")[:10]}
            cursor = message.get("next-cursor") if items else None
            print(f"    '{query}': {len(scanned)} read, {len(found)} matched", flush=True)
            time.sleep(0.5)
    rows = sorted(found.values(), key=lambda r: (r["year"], r["doi"]))
    years = Counter(r["year"] for r in rows)
    return {str(y): years[y] for y in YEARS}, rows, len(scanned)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mailto", help="contact address, recommended by Crossref")
    parser.add_argument("--out", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "publication-counts/1.0" + (f" (mailto:{args.mailto})" if args.mailto else "")

    results = []
    for name, (loose_query, queries, pattern) in TERMS.items():
        path = out / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".json")
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            print(f"{name}: stored result used")
        else:
            print(f"{name}: collecting")
            loose = loose_counts(session, loose_query)
            phrase, titles, scanned = phrase_counts(session, queries, pattern)
            record = {
                "term": name, "source": "Crossref REST API /works", "filter": PERIOD,
                "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "loose": {"query_title": loose_query, "query_bibliographic": "security", "annual_counts": loose,
                          "ols_slope": round(ols_slope(list(loose.values())), 6)},
                "phrase": {"candidate_queries": queries, "title_regex": pattern, "records_scanned": scanned,
                           "annual_counts": phrase, "ols_slope": round(ols_slope(list(phrase.values())), 6),
                           "matched_records": titles},
            }
            record["sha256"] = hashlib.sha256(
                json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results.append(record)

    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["term", "count_type", *YEARS, "total", "ols_slope"])
        for record in results:
            for kind in ("loose", "phrase"):
                counts = list(record[kind]["annual_counts"].values())
                writer.writerow([record["term"], kind, *counts, sum(counts), record[kind]["ols_slope"]])
                print(f"{record['term']:<28}{kind:<8}{counts}  slope {record[kind]['ols_slope']:+.2f}")
    print(f"\nFinished: {out.resolve()}")


if __name__ == "__main__":
    main()
