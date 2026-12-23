"""Count the public GitHub repositories created per year whose name, description or topics match each PMT.

python github_repository_counts.py

The phrase of a PMT is the first alternative of its literature query in ../Elsevier_PTs/PT_NoP.py. HTTPS is left
out because its string matches every web address in a description. The script writes github_repository_counts.csv.
It uses the public repository search API without a key and waits between requests, so it runs for about 25 minutes.
Later runs can return other counts, because repositories are deleted, renamed and indexed again.
"""

import ast
import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PMTS = HERE.parent / "Elsevier_PTs"
YEARS = (2019, 2024)
COMPLETED = ("MOVING TARGET DEFENSE", "VULNERABILITY SCANNER", "CODE SIGNING", "PASSWORD HASHING")  # queries with wildcards


def plain(text):
    return re.sub(r"[^a-z0-9]", "", text.lower().replace(" (ibe)", ""))


def first_alternative(query):
    """Return the text before the first top-level OR, without brackets, wildcards and AND."""
    depth = 0
    for i, character in enumerate(query):
        depth += (character == "(") - (character == ")")
        if depth == 0 and query[i:i + 4] == " OR ":
            query = query[:i]
            break
    return re.sub(r"\s+", " ", re.sub(r"[*(){}]", "", query).replace(" AND ", " ")).strip()


def search_phrases():
    """Map every publication column of PT_NoPs.csv that the model uses to its search phrase."""
    tree = ast.parse((PMTS / "PT_NoP.py").read_text(encoding="utf-8"))
    queries, names = [ast.literal_eval(node.value) for node in ast.walk(tree)
                      if isinstance(node, ast.Assign) and isinstance(node.value, ast.List) and len(node.value.elts) > 80][:2]
    by_name = {plain(name): query for name, query in zip(names, queries)}
    with (PMTS / "PT_NoPs.csv").open(encoding="utf-8-sig", newline="") as stream:
        columns = {plain(c.removeprefix("Solution_").removesuffix("_Papers")): c for c in next(csv.reader(stream))}
    with (HERE.parents[1] / "B-MTGNN" / "data" / "data.csv").open(encoding="utf-8-sig", newline="") as stream:
        used = [c.replace("Solution_", "").replace("_Mentions", "") for c in next(csv.reader(stream))[45:]]
    phrases = {columns[plain(name)]: first_alternative(by_name[plain(name)]) for name in used if name != "HTTPS"}
    for name in COMPLETED:
        phrases[columns[plain(name)]] = f'"{name}"'
    return phrases


def count(phrase, year):
    query = urllib.parse.quote(f"{phrase} created:{year}-01-01..{year}-12-31")
    request = urllib.request.Request(f"https://api.github.com/search/repositories?per_page=1&q={query}",
                                     headers={"Accept": "application/vnd.github+json", "User-Agent": "python-urllib"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)["total_count"]
        except OSError:
            time.sleep(25)
    raise RuntimeError(f"No answer for {phrase!r} in {year}")


def main():
    rows = []
    for column, phrase in search_phrases().items():
        counts = []
        for year in YEARS:
            counts.append(count(phrase, year))
            time.sleep(6.3)
        rows.append([column, phrase, *counts])
    with (HERE / "github_repository_counts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["publication_column", "search_phrase", *(f"repositories_created_{year}" for year in YEARS)])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
