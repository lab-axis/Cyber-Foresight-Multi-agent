"""Compare monthly publication counts with indicators of incidents, software work and use (standard library only).

python indicator_analysis.py

- Threats: growth of publications against growth of recorded incidents for the 16 threats that have both.
- HTTPS: publications against the share of Chrome page loads over HTTPS and of HTTPS home pages (HTTP Archive).
- Controls: publications against reported use in UK businesses and in enterprises of the European Union.
- Repositories: publications against the public GitHub repositories created for 97 PMTs.

The extracts and their sources are described in ../README.MD. Writes indicator_analysis.json within a few seconds.
"""

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SEED = 20261222
CHROME_PLATFORMS = ("Windows", "Mac", "Linux", "ChromeOS", "Android")
THREATS = (
    "Account Hijacking", "Advanced persistent threat", "Backdoor", "Botnet", "Brute Force Attack", "Cryptojacking",
    "DDoS", "Disinformation/Misinformation", "Malware", "Password Attack", "Phishing", "Ransomware",
    "Targeted Attack", "Trojan", "Vulnerability", "Zero-day",
)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ranks(values):
    """Ranks from 1, with the mean rank for ties."""
    order = sorted(range(len(values)), key=values.__getitem__)
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            out[k] = (i + j) / 2 + 1
        i = j + 1
    return out


def correlation(a, b):
    """Rank correlation of two lists that are already ranked."""
    center = (len(a) + 1) / 2
    return (sum(u * v for u, v in zip(a, b)) - len(a) * center ** 2) / math.sqrt(
        sum((u - center) ** 2 for u in a) * sum((v - center) ** 2 for v in b))


def exact_spearman(x, y):
    """Rank correlation with its exact two-sided permutation p value (dynamic programming over subsets)."""
    a, b = ranks(x), ranks(y)
    n, center = len(a), (len(a) + 1) / 2
    layer = {0: Counter({0.0: 1})}
    for u in a:
        following = defaultdict(Counter)
        for used, sums in layer.items():
            for j in range(n):
                if not used >> j & 1:
                    for total, ways in sums.items():
                        following[used | 1 << j][total + u * b[j]] += ways
        layer = following
    null, = layer.values()
    observed = abs(sum(u * v for u, v in zip(a, b)) - n * center ** 2)
    extreme = sum(ways for total, ways in null.items() if abs(total - n * center ** 2) >= observed - 1e-9)
    return {"n": n, "rank_correlation": correlation(a, b), "exact_p": extreme / math.factorial(n)}


def sampled_spearman(x, y, draws=10_000):
    """Rank correlation with a Monte Carlo permutation p value and a percentile interval over resampled PMTs."""
    generator = random.Random(SEED)
    a, b = ranks(x), ranks(y)
    n, center = len(a), (len(a) + 1) / 2
    observed = correlation(a, b)
    norm = math.sqrt(sum((u - center) ** 2 for u in a) * sum((v - center) ** 2 for v in b))
    shuffled, extreme = b[:], 0
    for _ in range(draws):
        generator.shuffle(shuffled)
        extreme += abs(sum(u * v for u, v in zip(a, shuffled)) - n * center ** 2) >= abs(observed) * norm - 1e-9
    resampled = []
    for _ in range(draws // 2):
        index = generator.choices(range(n), k=n)
        resampled.append(correlation(ranks([x[i] for i in index]), ranks([y[i] for i in index])))
    resampled.sort()
    return {"n": n, "rank_correlation": observed, "permutation_p": (extreme + 1) / (draws + 1),
            "bootstrap_95": [resampled[round(.025 * len(resampled))], resampled[round(.975 * len(resampled)) - 1]]}


def log_growth(first, last):
    return math.log((last + .5) / (first + .5))


def yearly_publications(counts, column, year):
    months = [int(float(row[column])) for row in counts if row["Date"].startswith(f"{year}-")]
    assert len(months) == 12
    return sum(months)


def threats(permutations=20_000):
    """Compare publication growth with incident growth over successive windows of one to four years."""
    rows = csv_rows(REPO / "Dataset" / "CT-0711-0125.csv")
    plain = lambda text: "".join(c for c in text.lower() if c.isalnum())
    papers = {plain(c.removeprefix("Papers_")): c for c in rows[0] if c.startswith("Papers_")}
    years = [2011 + (6 + i) // 12 for i in range(len(rows))]

    def annual(column):
        total = Counter()
        for row, year in zip(rows, years):
            total[year] += float(row[column] or 0)
        return total

    data = {t: (annual(t + "-ALL"), annual(papers[plain(t)])) for t in THREATS}      # incidents, publications

    def scores(chosen, kind, end, width):
        """Standardized ranks of the growth from one window to the next."""
        recent, earlier = range(end - width + 1, end + 1), range(end - 2 * width + 1, end - width + 1)
        rank = ranks([log_growth(sum(data[t][kind][y] for y in earlier), sum(data[t][kind][y] for y in recent))
                      for t in chosen])
        norm = math.sqrt(sum((r - mean(rank)) ** 2 for r in rank))
        return [(r - mean(rank)) / norm for r in rank]

    def windows(chosen, width, incidents_later=0, publications_later=0):
        ends = range(2011 + 2 * width, 2025 - max(incidents_later, publications_later))
        return {end: (scores(chosen, 0, end + incidents_later, width), scores(chosen, 1, end + publications_later, width))
                for end in ends}

    def correlations(pairs):
        return {end: sum(a * b for a, b in zip(x, y)) for end, (x, y) in pairs.items()}

    def permutation_p(pairs):
        size = range(len(THREATS))
        table = [[sum(x[i] * y[j] for x, y in pairs.values()) for j in size] for i in size]
        observed = abs(sum(table[i][i] for i in size))
        extreme = sum(abs(sum(row[j] for row, j in zip(table, order))) >= observed - 1e-9 for order in orders)
        return (extreme + 1) / (permutations + 1)

    generator = random.Random(SEED)
    orders = [generator.sample(range(len(THREATS)), len(THREATS)) for _ in range(permutations)]
    totals = {t: [sum(series[y] for y in range(2012, 2025)) for series in pair] for t, pair in data.items()}
    frequent = [t for t in THREATS if min(totals[t]) >= 500]
    result = {"incidents_and_publications_2012_2024": totals, "windows": {}}
    for width in (1, 2, 3, 4):
        pairs = windows(THREATS, width)
        by_year = correlations(pairs)
        omitted = [mean(correlations(windows([t for t in THREATS if t != left], width)).values()) for left in THREATS]
        entry = {
            "rank_correlation_by_end_year": by_year,
            "mean_rank_correlation": mean(by_year.values()),
            "permutation_p": permutation_p(pairs),
            "range_omitting_one_threat": [min(omitted), max(omitted)],
            "threats_with_500_of_both": [len(frequent), mean(correlations(windows(frequent, width)).values())],
        }
        for name, later in (("publications_then_incidents_of_next_window", (width, 0)),
                            ("incidents_then_publications_of_next_window", (0, width))):
            shifted = windows(THREATS, width, *later)
            entry[name] = {"end_years": len(shifted), "mean_rank_correlation": mean(correlations(shifted).values()),
                           "permutation_p": permutation_p(shifted)}
        result["windows"][f"{width}_year"] = entry
    return result


def https(counts):
    """Compare HTTPS publications with observed HTTPS use, in monthly levels and in year-on-year changes."""
    publications = {row["Date"]: int(row["Solution_HTTPS_Papers"]) for row in counts
                    if "2016-01" <= row["Date"] <= "2024-12"}
    weeks = defaultdict(list)
    for row in csv_rows(HERE / "chrome_https_weekly_2016_2024.csv"):
        weeks[row["date"][:7]].append(row)
    months = sorted(publications)
    assert len(months) == 108 and set(months) == set(weeks)
    monthly = [publications[month] for month in months]
    changes = lambda values: [b - a for a, b in zip(values, values[12:])]
    platforms = {}
    for platform in CHROME_PLATFORMS:
        share = [mean(float(row[platform]) for row in weeks[month]) for month in months]
        platforms[platform] = {
            "first_year_percent": 100 * mean(share[:12]), "last_year_percent": 100 * mean(share[-12:]),
            "level_spearman": correlation(ranks(monthly), ranks(share)),
            "yoy_change_spearman": correlation(ranks(changes(monthly)), ranks(changes(share))),
        }
    crawls = [{
        "year": int(row["year"]), "https_home_pages": int(row["https_home_pages"]),
        "crawled_home_pages": int(row["crawled_home_pages"]),
        "https_percent": 100 * int(row["https_home_pages"]) / int(row["crawled_home_pages"]),
        "publication_count_in_calendar_year": sum(v for m, v in publications.items() if m.startswith(row["year"])),
    } for row in csv_rows(HERE / "http_archive_https_mobile.csv")]
    return {"months": len(months), "yoy_changes": len(months) - 12, "weekly_rows": sum(map(len, weeks.values())),
            "publications_2016": sum(monthly[:12]), "publications_2024": sum(monthly[-12:]),
            "chrome_page_loads": platforms, "http_archive_mobile": crawls}


def uk_businesses(counts):
    result = defaultdict(list)
    for row in csv_rows(HERE / "uk_business_controls.csv"):
        edition, column = int(row["edition"]), f"Solution_{row['pmt']}_Papers"
        result[row["pmt"]].append({
            "edition": edition, "business_percent": int(row["percent"]), "business_base": int(row["business_base"]),
            "publications": yearly_publications(counts, column, edition),
            "prior_year_publications": yearly_publications(counts, column, edition - 1),
        })
    assert all([entry["edition"] for entry in entries] == [2022, 2023, 2024] for entries in result.values())
    return result


def eu_enterprises(counts):
    survey = defaultdict(dict)
    for row in csv_rows(HERE / "eurostat_security_measures.csv"):
        survey[row["pmt"]][int(row["year"])] = float(row["percent_of_enterprises"])
    papers = {pmt: {year: yearly_publications(counts, f"Solution_{pmt}_Papers", year) for year in (2016, 2019, 2022, 2024)}
              for pmt in survey}
    complete = [pmt for pmt, percent in survey.items() if len(percent) == 3]
    change = [survey[pmt][2024] - survey[pmt][2019] for pmt in complete]
    growth = lambda first, last: [log_growth(papers[pmt][first], papers[pmt][last]) for pmt in complete]
    return {
        "measures": {pmt: {"percent": survey[pmt], "publications": papers[pmt]} for pmt in survey},
        "growth_2019_2024_vs_change_in_use": exact_spearman(growth(2019, 2024), change),
        "growth_2016_2019_vs_change_in_use": exact_spearman(growth(2016, 2019), change),
        "level_2024_vs_use_2024": exact_spearman([papers[pmt][2024] for pmt in survey],
                                                 [survey[pmt][2024] for pmt in survey]),
    }


def github_repositories(counts):
    rows = [(yearly_publications(counts, row["publication_column"], 2019),
             yearly_publications(counts, row["publication_column"], 2024),
             int(row["repositories_created_2019"]), int(row["repositories_created_2024"]))
            for row in csv_rows(HERE / "github_repository_counts.csv")]
    assert len(rows) == 97
    selections = {"all": rows, "ten_or_more_publications": [row for row in rows if min(row[:2]) >= 10]}
    return {name: {
        "growth": sampled_spearman([log_growth(*row[:2]) for row in chosen], [log_growth(*row[2:]) for row in chosen]),
        "level_2019": sampled_spearman([row[0] for row in chosen], [row[2] for row in chosen]),
        "level_2024": sampled_spearman([row[1] for row in chosen], [row[3] for row in chosen]),
        "share_with_more_publications": mean(row[1] > row[0] for row in chosen),
        "share_with_more_repositories": mean(row[3] > row[2] for row in chosen),
    } for name, chosen in selections.items()}


def rounded(value):
    """Keep ten significant digits, so that a rerun on another platform writes the same file."""
    if isinstance(value, dict):
        return {str(key): rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    return float(f"{value:.10g}") if isinstance(value, float) else value


def main():
    counts = csv_rows(HERE.parent / "Elsevier_PTs" / "PT_NoPs.csv")
    result = {"threats": threats(), "https": https(counts), "uk_business_controls": uk_businesses(counts),
              "eurostat": eu_enterprises(counts), "github": github_repositories(counts)}
    output = HERE / "indicator_analysis.json"
    output.write_text(json.dumps(rounded(result), indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote", output)


if __name__ == "__main__":
    main()
