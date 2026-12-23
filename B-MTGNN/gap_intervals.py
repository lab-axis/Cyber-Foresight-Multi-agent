"""Mean gaps, slopes and their intervals from the released forecasts and stored dropout passes (NumPy only).

python gap_intervals.py

Recomputes the ten Threat-PMT relations of Table 2 from the released gap files, and the intervals of the
supplementary gap table from 500 individual passes at December 2024 (rolling_origin_forecasts.py --joint-passes).
Writes model/Bayesian/rolling_origin/gap_intervals.json.
"""

import numpy as np

from evaluation_data import RELEASED, RESULTS, annual_levels, csv_rows, load_history, plain_name, series_columns, write_json

# relation: mean gap and slope of Table 2; intervals of the mean gap and of the slope in the supplementary table
REPORTED = {
    "DDoS/NLP/LLM": ("0.004", "-0.00004", (-.002, .008, -.0055, .0036)),
    "DDoS/Penetration_testing": ("0.031", "0.00014", (.026, .033, -.0051, .0018)),
    "DDoS/Blackholing": ("0.032", "-0.00015", (.026, .034, -.0053, .0015)),
    "DDoS/Rank_correlation": ("0.034", "0.00014", (.028, .035, -.0050, .0018)),
    "DDoS/Blacklisting": ("0.034", "0.00005", (.028, .035, -.0051, .0017)),
    "Malware/IDS/IPS": ("0.029", "0.00042", (.017, .039, -.0095, .0106)),
    "Malware/Access_control": ("0.042", "0.00099", (.031, .051, -.0094, .0082)),
    "Malware/NLP/LLM": ("0.051", "-0.00026", (.040, .058, -.0096, .0065)),
    "Malware/Anomaly_detection": ("0.052", "0.00118", (.039, .060, -.0089, .0082)),
    "Malware/Game_theory": ("0.072", "0.00010", (.061, .078, -.0088, .0058)),
}


def released_gaps(names):
    """Read the annual gaps of all relations and the input columns of their threat and PMT."""
    threat, pmt = series_columns(names)
    threat["phishing"] = names.index("Phishing-ALL")            # the released Phishing file uses the incident series
    labels, pairs, gaps = [], [], []
    for path in sorted((RELEASED / "gap").glob("*_gap.csv")):
        name = path.stem.removesuffix("_gap")
        plain = plain_name(name)
        key = next(k for k in sorted(threat) if k in plain or plain in k)
        for row in csv_rows(path):
            labels.append(f"{name}/{row['Solution']}")
            pairs.append((threat[key], pmt[plain_name(row["Solution"])]))
            gaps.append([float(row[year]) for year in ("2025", "2026", "2027")])
    return labels, np.array(pairs), np.array(gaps)


def main():
    history, names = load_history()
    labels, pairs, released = released_gaps(names)
    table_2 = {}
    for relation, (gap, slope, _) in REPORTED.items():
        years = released[labels.index(relation)]
        table_2[relation] = {"mean_gap": float(years.mean()), "slope": float(years[2] - years[0]) / 2}
        assert (f"{years.mean():.3f}", f"{(years[2] - years[0]) / 2:.5f}") == (gap, slope), relation

    passes = np.load(RESULTS / "december_2024_joint_passes.npz")["passes"].astype(float)
    level = annual_levels(history, passes.transpose(1, 0, 2), history.max())             # year, pass, series
    gap = level[:, :, pairs[:, 0]] - level[:, :, pairs[:, 1]]
    ends = np.concatenate([np.percentile(gap.mean(0), [2.5, 97.5], 0),
                           np.percentile((gap[2] - gap[0]) / 2, [2.5, 97.5], 0)])
    intervals = {k: [round(float(v), 4) for v in ends[:, labels.index(k)]] for k in REPORTED}
    difference = np.abs(np.array(list(intervals.values())) - np.array([v[2] for v in REPORTED.values()])).max(0)
    assert len(labels) == 163 and difference[:2].max() < .0035 and difference[2:].max() < .0025
    write_json(RESULTS / "gap_intervals.json", {
        "table_2": table_2,
        "passes": len(passes),
        "relations": len(labels),
        "mean_gap_and_slope_intervals_95": intervals,
        "largest_difference_from_reported": {"mean_gap": round(float(difference[:2].max()), 4),
                                              "slope": round(float(difference[2:].max()), 4)},
        "largest_difference_from_released_annual_gap": round(float(np.abs(gap.mean(1).T - released).max()), 4),
        "mean_gap_intervals_excluding_zero": int(((ends[0] > 0) | (ends[1] < 0)).sum()),
        "slope_intervals_excluding_zero": int(((ends[2] > 0) | (ends[3] < 0)).sum()),
    })


if __name__ == "__main__":
    main()
