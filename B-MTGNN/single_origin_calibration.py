"""Calibration of the December 2022 forecasts on the 25 months observed afterwards (NumPy only).

python single_origin_calibration.py

model/Bayesian/december_2022_origin/forecasts holds the forecasts of the original B-MTGNN study for the 16 threats
with incident records (https://github.com/zaidalmahmoud/Cyber-trend-forecasting, commit 9055ddd8, MIT license).
Multipliers of the released half-widths are chosen on January to December 2023 and assessed on January 2024 to
January 2025. The forecasts of this study are compared with January 2025, the only later month in the data.
Writes model/Bayesian/december_2022_origin/calibration.json.
"""

import math
from statistics import linear_regression, mean, median

from evaluation_data import MODEL, RELEASED, SMOOTHED, csv_rows, read_forecast, write_json

ORIGIN = MODEL / "december_2022_origin"
THREATS = (
    "Account Hijacking", "Advanced persistent threat", "Backdoor", "Botnet", "Brute Force Attack", "Cryptojacking",
    "DDoS", "Disinformation_Misinformation", "Malware", "Password Attack", "Phishing", "Ransomware",
    "Targeted Attack", "Trojan", "Vulnerability", "Zero-day",
)
CALIBRATION, ASSESSMENT = slice(0, 12), slice(12, 25)            # months after the origin


def column(threat):
    return threat.replace("_", "/") + "-ALL"


def empirical_quantile(values, level):
    ordered = sorted(values)
    lower, fraction = divmod((len(ordered) - 1) * level, 1)
    i = int(lower)
    return ordered[i] + fraction * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])


def interval_summary(rows, half_width, nominal, scale):
    """Hits, mean width and mean interval score; widths and scores are divided by the level of each series."""
    hits, widths, scores = {}, [], []
    for threat, series in rows.items():
        hits[threat] = 0
        for y, center, half in series[ASSESSMENT]:
            half = half_width(threat, half)
            miss = abs(y - center) - half
            hits[threat] += miss <= 0
            widths.append(2 * half / scale[threat])
            scores.append((2 * half + 2 * max(0, miss) / (1 - nominal)) / scale[threat])
    return {"test_hits": sum(hits.values()), "test_total": len(widths), "test_hits_by_category": hits,
            "mean_scaled_width": mean(widths), "mean_scaled_interval_score": mean(scores)}


def december_2024_forecast(observations):
    """Compare each incident forecast of this study with January 2025."""
    checks = {}
    for threat in THREATS:
        forecast = read_forecast(RELEASED / "data" / f"{threat}-ALL.txt")
        assert len(forecast["Data"]) == 162 and len(forecast["Forecast"]) == 36
        assert all(math.isclose(v, float(row[column(threat)]), abs_tol=1e-6, rel_tol=1e-6)
                   for v, row in zip(forecast["Data"], observations))
        largest = max(map(abs, forecast["Data"]))                # scale of the released 'Variance' field
        for half, variance in zip(forecast["95% Confidence"], forecast["Variance"], strict=True):
            assert math.isclose(half, 1.96 * math.sqrt(largest * variance / 10), rel_tol=1e-5)
        y, center, half = float(observations[-1][column(threat)]), forecast["Forecast"][0], forecast["95% Confidence"][0]
        checks[threat] = {"forecast": center, "smoothed_observation": y, "half_width": half,
                          "inside_mean_band": abs(y - center) <= half,
                          "inside_draw_spread": abs(y - center) <= math.sqrt(10) * half}
    return checks


def main():
    observations = csv_rows(SMOOTHED)
    history, later = observations[126:138], observations[138:]
    assert history[-1]["Date"] == "Dec-22" and len(later) == 25
    assert [later[i]["Date"] for i in (0, 11, 12, 24)] == ["Jan-23", "Dec-23", "Jan-24", "Jan-25"]

    rows, scale, errors = {}, {}, {}
    for threat in THREATS:
        forecast = read_forecast(ORIGIN / "forecasts" / f"{threat}-ALL.txt")
        assert len(forecast["Data"]) == 138
        actual = [float(row[column(threat)]) for row in later]
        centers, half_widths = forecast["Forecast"][:25], forecast["95% Confidence"][:25]
        assert min(half_widths) > 0
        rows[threat] = list(zip(actual, centers, half_widths))
        scale[threat] = mean(abs(float(row[column(threat)])) for row in history)

        fit = linear_regression(range(12), forecast["Data"][-12:])
        baselines = {"persistence": [forecast["Data"][-1]] * 25,
                     "linear": [fit.intercept + fit.slope * t for t in range(12, 37)]}
        error = mean(abs(a - b) for a, b in zip(actual, centers))
        errors[threat] = {
            "mae_reduction": {name: 1 - error / mean(abs(a - b) for a, b in zip(actual, values))
                              for name, values in baselines.items()},
            "direction_agrees": (linear_regression(range(25), actual).slope
                                 * linear_regression(range(25), centers).slope > 0),
        }

    ratios = {threat: [abs(y - center) / half for y, center, half in series] for threat, series in rows.items()}
    reference = [value for series in ratios.values() for value in series[CALIBRATION]]

    def released_width(multiplier, nominal):
        summary = interval_summary(rows, lambda threat, half: multiplier * half, nominal, scale)
        by_month = {later[m]["Date"]: sum(series[m] <= multiplier for series in ratios.values()) for m in range(12, 25)}
        return {"multiplier": multiplier, "test_hits_by_month": by_month, **summary}

    # a comparator with the same centers, target and calibration months; its width is constant within a series
    fixed = empirical_quantile([abs(y - center) / scale[threat] for threat, series in rows.items()
                                for y, center, _ in series[CALIBRATION]], .95)
    transfer = {}
    for threat in THREATS:
        others = [value for name in THREATS if name != threat for value in ratios[name][CALIBRATION]]
        multiplier = empirical_quantile(others, .95)
        transfer[threat] = {"calibration_rows": len(others), "multiplier": multiplier,
                            "test_hits": sum(value <= multiplier for value in ratios[threat][ASSESSMENT])}

    baselines = {}
    for name in ("persistence", "linear"):
        reductions = [error["mae_reduction"][name] for error in errors.values()]
        wins = sum(value > 0 for value in reductions)
        baselines[name] = {
            "wins": wins, "median_mae_reduction": median(reductions),
            "one_sided_sign_test": sum(math.comb(16, i) for i in range(wins, 17)) / 2 ** 16,
        }
    write_json(ORIGIN / "calibration.json", {
        "series": len(rows),
        "calibration_rows": len(reference),
        "released_mean_band_all_months": {"hits": sum(v <= 1 for r in ratios.values() for v in r), "of": 25 * len(rows)},
        "released_mean_band": released_width(1, .95),
        "dropout_draw_spread": released_width(math.sqrt(10), .95),
        "calibrated": {str(q): released_width(empirical_quantile(reference, q), q) for q in (.5, .8, .9, .95)},
        "constant_width_95": {"multiplier": fixed,
                              **interval_summary(rows, lambda threat, _: fixed * scale[threat], .95, scale)},
        "calibrated_without_the_assessed_series_95": {
            "test_hits": sum(row["test_hits"] for row in transfer.values()), "by_category": transfer},
        "direction_matches": sum(error["direction_agrees"] for error in errors.values()),
        "point_baselines": baselines,
        "december_2024_forecast_in_january_2025": december_2024_forecast(observations),
    })


if __name__ == "__main__":
    main()
