"""Apply the released model at earlier forecast origins and repeat its dropout passes (requires PyTorch).

python rolling_origin_forecasts.py
    applies the released checkpoint at 95 monthly origins, February 2017 to December 2024 (about ten minutes on a
    CPU), and writes model/Bayesian/rolling_origin/forecasts.npz.
python rolling_origin_forecasts.py --repeat-supplied 1000 --device cuda
    repeats the ten passes behind the December 2024 forecast and stores the first and last forecast month of each set
    in december_2024_repeated_passes.npz.
python rolling_origin_forecasts.py --joint-passes 500 --device cuda
    stores individual passes at December 2024 for all series in december_2024_joint_passes.npz.
python rolling_origin_forecasts.py --test-errors
    writes the relative absolute error of the DDoS and Malware series over the test window to test_errors.json.
python rolling_origin_forecasts.py --refit all --device cuda
    re-estimates the network at 16 half-yearly origins with the settings of hp.txt and writes refit_errors_all.json.
    'all' uses every window observed at the origin; 'segment' keeps the training period of the released model.

Each series is scaled by its maximum absolute value over the months known at the origin, so that no later information
enters a historical forecast. Only '--test-errors' scales by the whole table, as train_test.py does. The random
seeds are fixed; the dropout samples are the stored ones when the script runs on the device shown above.
"""

import argparse
import ast
import json
import random

import numpy as np
import torch
from torch import nn

from evaluation_data import GROUPS, MODEL, RESULTS, load_history, with_january_2025, write_json
from net import gtnet

HORIZON, WINDOW = 36, 10
TEST_WINDOW = slice(126, 162)                    # January 2022 to December 2024
TRAINING_END = 69                                # months in the training period of the released model


def network(settings, device):
    return gtnet(True, True, settings[0], 142, device, None, dropout=settings[7], subgraph_size=settings[6],
                 node_dim=settings[9], dilation_exponential=settings[8], conv_channels=settings[2],
                 residual_channels=settings[3], skip_channels=settings[4], end_channels=settings[5], seq_length=WINDOW,
                 in_dim=1, out_dim=HORIZON, layers=settings[-2], propalpha=settings[10], tanhalpha=settings[11],
                 layer_norm_affline=False).to(device)


def read_checkpoint(path):
    """Read a safetensors file of float32 tensors: length of the header, JSON header, values."""
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    tensors = {}
    for name, entry in json.loads(raw[8:start]).items():
        if name != "__metadata__":
            first, last = entry["data_offsets"]
            tensors[name] = torch.tensor(np.frombuffer(raw[start + first:start + last], "<f4").reshape(entry["shape"]))
    return tensors


def released_model(settings, device):
    model = network(settings, device)
    model.load_state_dict(read_checkpoint(MODEL / "o_model.safetensors"))
    return model.train()                         # dropout stays active


def scale_of(history, known):
    return np.maximum(np.abs(history[:known]).max(0), 1e-9)


def dropout_passes(model, history, n, count, batch, device, known=None):
    """Draw 'count' individual passes from the ten months before origin n; returns pass x month x series."""
    scale = scale_of(history, known or n)
    x = torch.tensor(history[n - WINDOW:n] / scale, dtype=torch.float32, device=device).T[None, None]
    x = x.expand(batch, -1, -1, -1)
    drawn = []
    with torch.no_grad():
        while sum(map(len, drawn)) < count:
            drawn.append((model(x)[..., 0].cpu().numpy() * scale).astype(np.float32))
    return np.concatenate(drawn)[:count]


def forecasts(history, model, device, origins, output):
    mean, sd = [], []
    for n in origins:
        torch.manual_seed(n)
        draws = dropout_passes(model, history, n, 10, 16, device)
        mean.append(draws.mean(0))
        sd.append(draws.std(0, ddof=1))
    np.savez_compressed(output, origins=np.array(origins), mean=np.stack(mean), sd=np.stack(sd))


def test_errors(history, names, model, device):
    torch.manual_seed(5)
    draws = dropout_passes(model, history, TEST_WINDOW.start, 300, 20, device, known=TEST_WINDOW.stop)
    sets = draws.reshape(30, 10, HORIZON, 142).mean(1)
    errors = {}
    for label, column in (("DDoS incidents", 0), ("DDoS publications", 16),
                          ("Malware incidents", 9), ("Malware publications", 25)):
        actual = history[TEST_WINDOW, column]
        error = np.abs(sets[:, :, column] - actual).sum(1) / np.abs(actual - actual.mean()).sum()
        errors[label] = {"mean": round(float(error.mean()), 3),
                         "range_over_30_sets": [round(float(error.min()), 3), round(float(error.max()), 3)]}
    return {"relative_absolute_error": errors}


def refit(history, observed, settings, rule, origins, device):
    """Train from scratch at each origin and compare with the released checkpoint and the last observed value."""
    released = np.load(RESULTS / "forecasts.npz")
    errors = {group: [] for group in GROUPS}
    inside = {group: [] for group in GROUPS}
    for n in origins:
        for seeder in (random.seed, np.random.seed, torch.manual_seed):
            seeder(1)
        scale = scale_of(history, n)
        z = torch.tensor(history[:n] / scale, dtype=torch.float32, device=device)
        s = torch.tensor(scale, dtype=torch.float32, device=device)
        starts = range(WINDOW, (TRAINING_END if rule == "segment" else n) - HORIZON)       # as in util.py
        x = torch.stack([z[i - WINDOW:i] for i in starts]).permute(0, 2, 1)[:, None]
        y = torch.stack([z[i:i + HORIZON] for i in starts]) * s
        model = network(settings, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings[1], weight_decay=1e-5)
        model.train()
        for _ in range(settings[-1]):
            for batch in torch.randperm(len(x)).split(8):
                batch = batch.to(device)
                model.zero_grad(set_to_none=True)
                (model(x[batch])[..., 0] * s - y[batch]).abs().sum().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 10)
                optimizer.step()
        draws = dropout_passes(model, history, n, 10, 20, device)
        mean, half = draws.mean(0), 1.96 * draws.std(0, ddof=1) / np.sqrt(10)

        k = min(HORIZON, len(observed) - n)
        level = np.abs(history[n - 12:n]).mean(0)
        live = (level > 0) & (np.abs(history[:n - 12]).max(0) > 0)
        checkpoint = released["mean"][list(released["origins"]).index(n)]
        for group, members in GROUPS.items():
            j = np.array([i for i in members if live[i]])
            actual = observed[n:n + k][:, j]
            known = ~np.isnan(actual)
            if not known.any():
                continue
            unit = np.broadcast_to(level[j], actual.shape)[known]
            candidates = (mean[:k, j], checkpoint[:k, j], np.repeat(history[n - 1:n, j], k, 0))
            errors[group].append([float((np.abs(actual - f)[known] / unit).mean()) for f in candidates])
            inside[group].append((np.abs(actual - mean[:k, j])[known] <= half[:k, j][known]).tolist())
        print(n, {g: [round(v, 2) for v in errors[g][-1]] for g in GROUPS if errors[g]}, flush=True)
    labels = "re_estimated", "released_checkpoint", "last_value"
    return {
        "rule": rule, "training_seed": 1, "origins": list(origins),
        "scaled_mean_absolute_error": {g: dict(zip(labels, np.mean(errors[g], 0).round(4).tolist())) for g in GROUPS},
        "mean_band_coverage": {g: round(float(np.mean(sum(inside[g], []))), 4) for g in GROUPS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--repeat-supplied", type=int, metavar="N", help="repeat the December 2024 forecast N times")
    task.add_argument("--joint-passes", type=int, metavar="N", help="store N individual passes at December 2024")
    task.add_argument("--test-errors", action="store_true", help="errors on January 2022 to December 2024")
    task.add_argument("--refit", choices=("all", "segment"), help="re-estimate the network at half-yearly origins")
    parser.add_argument("--origins", type=int, nargs="*", help="months known at the origin; default: all origins")
    parser.add_argument("--output", help="default: the file named above")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    history, names = load_history()
    settings = ast.literal_eval((MODEL / "hp.txt").read_text())
    if args.refit:
        observed = with_january_2025(history, names)
        origins = args.origins or range(72, 163, 6)            # June 2017 to December 2024
        result = refit(history, observed, settings, args.refit, origins, args.device)
        write_json(args.output or RESULTS / f"refit_errors_{args.refit}.json", result)
        return

    torch.set_num_threads(2)
    model = released_model(settings, args.device)
    if args.test_errors:
        write_json(args.output or RESULTS / "test_errors.json", test_errors(history, names, model, args.device))
    elif args.repeat_supplied:
        torch.manual_seed(20261222)
        draws = dropout_passes(model, history, 162, 10 * args.repeat_supplied, 16, args.device)[:, [0, HORIZON - 1]]
        np.savez_compressed(args.output or RESULTS / "december_2024_repeated_passes.npz",
                            first_and_last_month=draws.reshape(args.repeat_supplied, 10, 2, 142).mean(1))
    elif args.joint_passes:
        torch.manual_seed(20261222)
        np.savez_compressed(args.output or RESULTS / "december_2024_joint_passes.npz",
                            passes=dropout_passes(model, history, 162, args.joint_passes, 16, args.device))
    else:
        origins = args.origins or list(range(68, 163))         # February 2017 to December 2024
        forecasts(history, model, args.device, origins, args.output or RESULTS / "forecasts.npz")


if __name__ == "__main__":
    main()
