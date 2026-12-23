"""Inputs shared by the evaluation scripts: the smoothed history behind the released forecasts."""

import ast
import csv
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MODEL = HERE / "model" / "Bayesian"
RELEASED = MODEL / "forecast"
RESULTS = MODEL / "rolling_origin"
SMOOTHED = REPO / "Data_Preparation" / "Smoothed_CyberTrend_Forecasting.csv"
MONTHS = 162                                     # July 2011 to December 2024
GROUPS = {"incident": range(0, 16), "threat_publications": range(16, 42), "pmt_publications": range(44, 142)}


def csv_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_forecast(path):
    """Read one released forecast file; every line has the form 'Name: [values]'."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {name: ast.literal_eval(values) for name, values in (line.split(":", 1) for line in lines)}


def load_history():
    """Return the model input (162 months x 142 series) and its column names.

    The input is taken from the released forecast files, which store the history of every series, and is
    arranged in the column order of data/data.csv.
    """
    plain = lambda text: re.sub(r"[^a-z0-9]", "", text.lower())
    files = {plain(path.stem): path for path in (RELEASED / "data").glob("*.txt")}
    with (HERE / "data" / "data.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = next(csv.reader(stream))[1:]
    keys = [plain(name.removeprefix("Mentions-").removesuffix("_Mentions").removesuffix(" (IBE)")) for name in names]
    assert len(set(keys)) == len(names) == len(files) == 142
    # C order: the order in which PyTorch fills a dropout mask follows the memory layout of the input
    history = np.ascontiguousarray(np.array([read_forecast(files[key])["Data"] for key in keys]).T)
    assert history.shape == (MONTHS, 142)
    return history, names


def with_january_2025(history, names):
    """Append January 2025, which the released data contain for the 16 incident series only."""
    last = csv_rows(SMOOTHED)[-1]
    assert last["Date"] == "Jan-25"
    row = np.full((1, 142), np.nan)
    row[0, :16] = [float(last[name]) for name in names[:16]]
    return np.vstack([history, row])


def series_columns(names):
    """Column of every threat and PMT publication series, keyed by a normalized name."""
    threat = {plain_name(names[j]): j for j in GROUPS["threat_publications"]}
    pmt = {plain_name(names[j]): j for j in GROUPS["pmt_publications"]}
    return threat, pmt


def plain_name(text):
    text = text.lower().replace("solution_", "").replace("_mentions", "").replace("mentions-", "").replace("-all", "")
    text = "".join(c for c in text if c.isalnum())
    return text.replace("ior", "iour").replace("iz", "is")          # the files mix American and British spelling


def annual_levels(past, future, constant):
    """Scale by one constant, smooth exponentially (0.1) over history and forecast, and average each year, as released."""
    state = past[0] / constant
    for x in past[1:]:
        state = .1 * x / constant + .9 * state
    smooth = []
    for x in future:
        state = .1 * x / constant + .9 * state
        smooth.append(state)
    smooth = np.array(smooth)
    return np.stack([smooth[k:k + 12].mean(0) for k in (0, 12, 24)])


def rounded(value):
    """Keep ten significant digits, so that a rerun on another platform writes the same file."""
    if isinstance(value, dict):
        return {str(key): rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.10g}")
    return value


def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rounded(result), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path)
