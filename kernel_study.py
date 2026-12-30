"""Paired kernel ablation for causal associative recall (Issue #4)."""

import argparse
import csv
from functools import partial
from pathlib import Path
import platform
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch

from attention import linear_scan, softmax_attention
from data import sample
from model import RecallNet
from train import run


def relu2_feature(x):
    """Keep a positive floor even when all the projections are negative."""
    return torch.relu(x).square() + 1e-4


KERNELS = {
    "softmax": softmax_attention,
    "elu": linear_scan,
    "relu2": partial(linear_scan, feature=relu2_feature),
}
SEEDS = (7, 42, 2026)
LENGTHS = (4, 8, 16, 32, 64)
BATCHES = 16


def summarize(rows):
    """Group by method and length, weighting the three training seeds equally."""
    groups = {}
    for row in rows:
        key = row["method"], row["test_pairs"]
        scores = groups.setdefault(key, {})
        if row["seed"] in scores:
            raise ValueError(f"Duplicate seed in {key}")
        scores[row["seed"]] = row["accuracy"]
    return {key: (mean(scores.values()), stdev(scores.values()))
            for key, scores in groups.items()}


@torch.no_grad()
def replay(model, device, row):
    """Revisit the longest test set, splitting errors by target multiplicity."""
    n = row["test_pairs"]
    gen = torch.Generator().manual_seed(10000 + n)
    unique_count = unique_errors = errors = 0
    example = None
    model.eval()
    for i in range(BATCHES):
        x, y = sample(64, n, gen, device)
        pred = model(x)[:, -n:].argmax(-1)
        wrong = pred != y
        # Every key is queried exactly once, so y is a permutation of record values.
        unique = (y.unsqueeze(1) == y.unsqueeze(2)).sum(-1) == 1
        unique_count += unique.sum().item()
        unique_errors += (wrong & unique).sum().item()
        errors += wrong.sum().item()
        if example is None and wrong.any():
            b, j = wrong.nonzero()[0].tolist()
            target, guess = y[b, j].item(), pred[b, j].item()
            example = (i * 64 + b, j, x[b, -n + j].item(), target, guess,
                       (y[b] == target).sum().item(), (y[b] == guess).sum().item())

    if errors != row["queries"] - row["correct"]:
        raise ValueError("Replay disagrees with the original evaluation")
    print(f"  Errors: singleton={unique_errors}/{unique_count}, "
          f"repeated={errors - unique_errors}/{row['queries'] - unique_count}")
    if example is not None:
        print("  First error (sequence, query, key, target, prediction, "
              "target count, prediction count):", example)


def study(device):
    rows = []
    # The baseline runner returns metrics only. Reload each checkpoint for
    # diagnostics, then discard it so that no weights enter the results folder.
    with TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "model.pt"
        for seed in SEEDS:
            for name, attention in KERNELS.items():
                measurements = run(name, attention, steps=500, seed=seed, device=device,
                                   batch=64, pairs=8, lengths=LENGTHS, batches=BATCHES,
                                   sampler=sample, save=checkpoint)
                model = RecallNet(attention).to(device)
                model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                replay(model, device, measurements[-1])
                rows.extend(measurements)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/kernels.csv"))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(platform.python_version(), torch.__version__, args.device)
    if args.device == "cuda":
        print(torch.cuda.get_device_name())
    rows = study(args.device)
    print("Accuracy: mean +/- sample standard deviation across seeds")
    for (method, n), (avg, sd) in summarize(rows).items():
        print(f"{method:8s} N={n:2d}  {avg:.3%} +/- {sd:.3%}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
