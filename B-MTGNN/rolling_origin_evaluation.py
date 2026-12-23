"""Rolling-origin evaluation of the released model (NumPy only, about one minute).

python rolling_origin_evaluation.py

model/Bayesian/rolling_origin/forecasts.npz holds, for 95 monthly origins from February 2017 to December 2024, the
mean and sample standard deviation of ten dropout passes of the released checkpoint over 36 months and 142 series
(see rolling_origin_forecasts.py). All origins follow the last training target of that checkpoint, every input is
scaled with data available at its origin, and a multiplier used at an origin comes only from outcomes observed by then.
Writes model/Bayesian/rolling_origin/evaluation.json.
"""

import csv
import json

import numpy as np

from evaluation_data import (
    GROUPS, HERE, REPO, RESULTS, annual_levels, load_history, plain_name, series_columns, with_january_2025, write_json,
)

TEST_FROM = 118                                  # months known at the April 2021 origin, the end of the validation segment
CASES = ["THREAT_BRUTE_FORCE_ATTACK", "PMT_IDS_IPS", "THREAT_DDOS", "PMT_NLP_LLM", "THREAT_INSIDER_THREAT",
         "PMT_CRYPTOGRAPHY", "THREAT_MALWARE", "PMT_ANOMALY_DETECTION", "THREAT_RANSOMWARE",
         "THREAT_SESSION_HIJACKING", "PMT_HTTPS", "THREAT_TARGETED_ATTACK", "PMT_ACCESS_CONTROL"]


def monthly_counts(history, observed):
    """Monthly counts before smoothing, in the column order of the forecaster input and for the same months."""
    with (REPO / "Data_Preparation" / "Cyber_Trend_Forecasting_All.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    assert rows[1][0] == "Jul-11" and rows[163][0] == "Jan-25"
    table = np.array([[float(x) for x in row[1:]] for row in rows[1:164]])
    smooth, level, trend = [table[0]], table[0], table[1] - table[0]
    for x in table[1:]:                                       # double exponential smoothing of the model input
        previous, level = level, .1 * x + .9 * (level + trend)
        trend = .3 * (level - previous) + .7 * trend
        smooth.append(level + trend)
    smooth = np.array(smooth)[:162]
    distance = [np.abs(smooth - history[:, j:j + 1]).max(0) for j in range(142)]
    columns = [int(d.argmin()) for d in distance]
    assert len(set(columns)) == 142
    assert all(d.min() <= 1e-6 * max(1, history[:, j].max()) for j, d in enumerate(distance))
    return np.where(np.isnan(observed), np.nan, table[:, columns])


def evaluate(history, observed, forecasts, counts):
    """Coverage, width and interval score of every interval method at the later origins."""
    origins, mean, sd = forecasts
    size, steps = len(origins), 36
    actual, count = np.full((2, size, steps, 142), np.nan)
    for a, n in enumerate(origins):
        k = min(steps, 163 - n)
        actual[a, :k], count[a, :k] = observed[n:n + k], counts[n:n + k]
    level = np.stack([np.abs(history[n - 12:n]).mean(0) for n in origins])
    live = np.stack([(level[a] > 0) & (np.abs(history[:n - 12]).max(0) > 0) for a, n in enumerate(origins)])
    level = np.where(live, level, np.nan)
    actual, count = np.where(live[:, None], actual, np.nan), np.where(live[:, None], count, np.nan)
    sd = np.where(sd > 0, sd, np.nan)
    last = np.repeat(np.stack([history[n - 1] for n in origins])[:, None], steps, 1)
    unit = np.repeat(level[:, None], steps, 1)
    top = np.stack([np.abs(history[:n]).max(0) for n in origins])[:, None]
    change = np.stack([[np.abs(history[h + 1:n] - history[:n - h - 1]).mean(0) for h in range(steps)] for n in origins])
    change = np.where(change > 0, change, np.nan)            # mean absolute past change over the same number of months
    test = np.array([a for a, n in enumerate(origins) if n >= TEST_FROM])
    methods = {"dropout_scaled": (mean, sd), "level_scaled": (mean, unit), "last_value_level_scaled": (last, unit),
               "last_value_change_scaled": (last, change)}

    def summary(center, half, target, ix):
        """Coverage, width and interval score; widths and scores are divided by the recent level of the series."""
        miss = np.abs(actual[:, :, ix] - center)
        valid = ~np.isnan(miss) & ~np.isnan(half) & ~np.isnan(sd[:, :, ix])
        width = 2 * half / unit[:, :, ix]
        score = width + 2 / (1 - target) * np.maximum(0, miss - half) / unit[:, :, ix]
        large = unit[:, :, ix] >= 1                           # recent level of at least one item per month
        hit = miss <= half
        by_series = [hit[:, :, j][valid[:, :, j]].mean() for j in range(len(ix)) if valid[:, :, j].any()]
        return {"rows": int(valid.sum()), "coverage": float(hit[valid].mean()),
                "mean_width": float(width[valid].mean()), "interval_score": float(score[valid].mean()),
                "interval_score_where_recent_level_is_at_least_1": [int((valid & large).sum()), float(score[valid & large].mean())],
                "interval_score_relative_to_series_maximum": float((score * unit[:, :, ix] / np.where(top > 0, top, np.nan)[:, :, ix])[valid].mean()),
                "coverage_by_horizon_year": [float(hit[:, s][valid[:, s]].mean()) for s in
                                             (slice(0, 12), slice(12, 24), slice(24, 36))],
                "series_below_target": [int(sum(c < target for c in by_series)), len(by_series)],
                "lowest_series_coverage": float(min(by_series))}, np.where(valid, score, np.nan)

    def covered(center, half, ix):
        valid = ~np.isnan(count[:, :, ix]) & ~np.isnan(half) & ~np.isnan(sd[:, :, ix])
        return [int(valid.sum()), float((np.abs(count[:, :, ix] - center) <= half)[valid].mean())]

    def calibrated(outcome, center, scale, target, ix, window=None):
        """Half-widths at the later origins; every multiplier uses only outcomes observed by its origin."""
        ratio = np.abs(outcome - center)[:, :, ix] / scale[:, :, ix]
        half = np.full(ratio.shape, np.nan)
        for a in test:
            for h in range(min(steps, 163 - origins[a])):
                past = np.flatnonzero(origins + h + 1 <= origins[a])
                past = past[-window:] if window else past
                half[a, h] = np.nanquantile(ratio[past, h], target) * scale[a, h, ix]
        return center[:, :, ix], half

    def average(made):                                        # equal-weight average of the endpoints, no fitted weight
        (c1, h1), (c2, h2) = made["dropout_scaled"], made["last_value_change_scaled"]
        return (c1 + c2) / 2, (h1 + h2) / 2

    out, multipliers = {}, {}
    for group, members in GROUPS.items():
        ix = np.array(members)
        error = np.abs(actual - mean)[:, :, ix]
        known = ~np.isnan(error)
        result = {"mean_absolute_error_relative_to_level_45_later_origins": {
            name: float((np.abs(actual - center)[:, :, ix] / unit[:, :, ix])[test][known[test]].mean())
            for name, center in (("forecast", mean), ("last_value", last))}}
        for label, half in (("archived_mean_band", 1.96 * sd / np.sqrt(10)), ("dropout_draw_spread", 1.96 * sd)):
            inside = error <= half[:, :, ix]
            result[label] = {"all_95_origins": [int(known.sum()), float(inside[known].mean())],
                             "45_later_origins": [int(known[test].sum()), float(inside[test][known[test]].mean())]}
        for window in (None, 24):
            for target in (.8, .95):
                table, scores, made = {}, {}, {}
                for label, (center, scale) in methods.items():
                    made[label] = calibrated(actual, center, scale, target, ix, window)
                    table[label], scores[label] = summary(*made[label], target, ix)
                made["average_of_dropout_and_change_scaled"] = average(made)
                table["average_of_dropout_and_change_scaled"] = summary(*average(made), target, ix)[0]
                for other in ("level_scaled", "last_value_level_scaled", "last_value_change_scaled"):
                    if other in scores:
                        pairs = [(np.nanmean(scores["dropout_scaled"][a]), np.nanmean(scores[other][a]))
                                 for a in test if (~np.isnan(scores[other][a])).any()]
                        table["dropout_scaled"][f"origins_with_lower_score_than_{other}"] = [
                            int(sum(x < y for x, y in pairs)), len(pairs)]
                result[f"target_{int(target * 100)}" + ("_24_origin_window" if window else "")] = table
                if not window:                                # the same intervals, and intervals calibrated on counts
                    refit = {k: calibrated(count, *methods[k], target, ix) for k in ("dropout_scaled", "last_value_change_scaled")}
                    refit["average_of_dropout_and_change_scaled"] = average(refit)
                    result[f"coverage_of_unsmoothed_counts_{int(target * 100)}"] = {
                        name: {k: covered(*chosen[k], ix) for k in refit}
                        for name, chosen in (("calibrated_on_smoothed_values", made), ("calibrated_on_counts", refit))}
        full = [a for a, n in enumerate(origins) if n + steps <= 162]
        agree = {}
        for label, chosen in (("59_origins", full), ("9_later_origins", [a for a in full if origins[a] >= TEST_FROM])):
            share = []
            for a in chosen:
                j = ix[live[a, ix]]
                share.append(np.mean(np.sign(mean[a, 35, j] - mean[a, 0, j]) ==
                                     np.sign(observed[origins[a] + 35, j] - observed[origins[a], j])))
            agree[label] = [len(chosen), float(np.mean(share)), float(min(share)), float(max(share))]
        result["first_to_last_direction_agreement"] = agree
        ratio = np.abs(actual - mean)[:, :, ix] / sd[:, :, ix]
        for h in range(steps):
            for target in (.8, .95):
                past = np.flatnonzero(origins + h + 1 <= 162)
                multipliers[group, h, target] = float(np.nanquantile(ratio[past, h], target))
        result["december_2024_multipliers"] = {str(q): [round(multipliers[group, h, q], 2) for h in (0, 11, 23, 35)]
                                               for q in (.8, .95)}
        out[group] = result
    return out, multipliers


def gap_agreement(history, names, forecasts):
    """Compare the sign, order and slope of the forecast gaps with the gaps of the later observations."""
    origins, mean, _ = forecasts
    threat, pmt = series_columns(names)
    pairs = []
    with (HERE / "data" / "graph.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.reader(stream):
            key = plain_name(row[0])
            key = key if key in threat else next(k for k in threat if k in key or key in k)
            pairs += [(threat[key], pmt[plain_name(p)]) for p in row[1:] if p]
    pairs = np.array(list(dict.fromkeys(pairs)))
    constant = history.max()

    def yearly(past, future):
        value = annual_levels(past, future, constant)
        return value[:, pairs[:, 0]] - value[:, pairs[:, 1]]

    def ranks(x):
        order = np.empty(len(x))
        order[np.argsort(x, kind="stable")] = np.arange(len(x))
        for v in np.unique(x):
            order[x == v] = order[x == v].mean()
        return order

    sign, rank, slope, reference = [], [], [], []
    for a, n in enumerate(origins):
        if n + 36 > 162:
            continue
        active = np.abs(history[n - 12:n]).mean(0) > 0
        use = active[pairs[:, 0]] & active[pairs[:, 1]]
        real, model = yearly(history[:n], history[n:n + 36]), yearly(history[:n], mean[a])
        keep = yearly(history[:n], np.repeat(history[n - 1:n], 36, 0))
        sign.append(np.mean(np.sign(model.mean(0)[use]) == np.sign(real.mean(0)[use])))
        reference.append(np.mean(np.sign(keep.mean(0)[use]) == np.sign(real.mean(0)[use])))
        rank.append(np.corrcoef(ranks(model.mean(0)[use]), ranks(real.mean(0)[use]))[0, 1])
        slope.append(np.mean(np.sign(model[2, use] - model[0, use]) == np.sign(real[2, use] - real[0, use])))
    return {"relations": len(pairs), "origins": len(sign), "mean_gap_sign_agreement": float(np.mean(sign)),
            "mean_gap_sign_agreement_last_value": float(np.mean(reference)),
            "median_rank_correlation_of_mean_gaps": float(np.median(rank)),
            "gap_slope_sign_agreement": float(np.mean(slope))}


def supplied_forecast(history, observed, multipliers):
    """Attach the December 2024 multipliers to the forecasts that the agents received."""
    repeated = np.load(RESULTS / "december_2024_repeated_passes.npz")["first_and_last_month"].astype(float)
    rising = repeated[:, 1] > repeated[:, 0]                  # direction of each repeated ten-pass mean
    series = {}
    with (REPO / "Multi-Agent" / "Results" / "Stage0" / "Forecast" / "node_state_series.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            series.setdefault(row["node_id"], []).append(row)
    table, inside, january, first_ratio, stability = {}, 0, {.8: 0, .95: 0, "mean_band": 0}, [], []
    for node, rows in series.items():
        rows.sort(key=lambda r: r["timestamp"])
        raw = np.array([r["value_raw"] for r in rows])
        z = np.array([r["value_z"] for r in rows])
        column = int(np.abs(history[-len(raw) + 36:] - raw[:-36, None]).max(0).argmin())
        assert np.array_equal(history[-len(raw) + 36:, column], raw[:-36])
        group = next(g for g, members in GROUPS.items() if column in members)
        unit = (raw.max() - raw.min()) / (z.max() - z.min())
        half = np.array([r["confidence_95_half_width_z"] for r in rows[-36:]]) * unit
        sd, center = half * np.sqrt(10) / 1.96, raw[-36:]
        band = lambda h, q: (max(0., center[h] - multipliers[group, h, q] * sd[h]),
                             center[h] + multipliers[group, h, q] * sd[h])
        low, high = band(35, .8)
        inside += low <= raw[-37] <= high
        same = float((rising[:, column] == (center[35] > center[0])).mean())
        stability.append(same)
        if raw[-37] > 1:
            first_ratio.append(float(center[0] / raw[-37]))
        if group == "incident":
            value = observed[162, column]
            january["mean_band"] += bool(abs(value - center[0]) <= half[0])
            for q in (.8, .95):
                low1, high1 = band(0, q)
                january[q] += bool(low1 <= value <= high1)
        if node in CASES:
            table[node] = {"december_2024": float(raw[-37]), "first_forecast_month": float(center[0]),
                           "month_36": float(center[35]), "month_36_80": [float(low), float(high)],
                           "supplied_direction": "increasing" if center[35] > center[0] else "decreasing",
                           "change_from_first_to_last_month": float(center[35] / center[0] - 1),
                           "same_direction_in_repeated_passes": same,
                           "mean_2027_relative_to_december_2024": float(center[24:].mean() / raw[-37] - 1),
                           "month_36_95": [float(x) for x in band(35, .95)],
                           "month_12_80": [float(x) for x in band(11, .8)],
                           "last_value_inside_month_36_80": bool(low <= raw[-37] <= high)}
    return {"agent_input_series": len(series), "last_value_inside_month_36_80_interval": int(inside),
            "supplied_direction_in_repeated_passes": {
                "sets_of_ten_passes": len(repeated), "same_in_95_percent_or_more": int((np.array(stability) >= .95).sum()),
                "same_in_less_than_80_percent": int((np.array(stability) < .8).sum()), "of": len(stability)},
            "first_forecast_month_relative_to_last_value": {"series_with_last_value_above_1": len(first_ratio),
                                                            "median": float(np.median(first_ratio))},
            "january_2025_incident_series": {"archived_mean_band": january["mean_band"], "calibrated_80": january[.8],
                                             "calibrated_95": january[.95], "of": 16},
            "case_series": {node: table[node] for node in CASES}}


def main():
    history, names = load_history()
    observed = with_january_2025(history, names)
    stored = np.load(RESULTS / "forecasts.npz")
    forecasts = stored["origins"], stored["mean"].astype(float), stored["sd"].astype(float)
    intervals, multipliers = evaluate(history, observed, forecasts, monthly_counts(history, observed))
    write_json(RESULTS / "evaluation.json", {
        "intervals": intervals,
        "gaps": gap_agreement(history, names, forecasts),
        "supplied_forecast": supplied_forecast(history, observed, multipliers),
    })


if __name__ == "__main__":
    main()
