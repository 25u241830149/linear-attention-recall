"""Train paired baselines or supply a custom attention function to run()."""

import argparse
import csv
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from attention import linear_scan, softmax_attention
from data import sample
from model import RecallNet

METHODS = {"softmax": softmax_attention, "elu": linear_scan}


@torch.no_grad()
def evaluate(model, pairs, device, batches=16, sampler=sample):
    model.eval()
    gen = torch.Generator().manual_seed(10000 + pairs)
    hits, total = 0, 0
    for _ in range(batches):
        x, target = sampler(64, pairs, gen, device)
        logits = model(x)[:, -target.size(1):]
        hits += (logits.argmax(-1) == target).sum().item()
        total += target.numel()
    return hits, total


def run(name, attention, *, steps=500, seed=42, device="cpu", batch=64,
        pairs=8, lengths=(4, 8, 16, 32), batches=16, sampler=sample, save=None):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = RecallNet(attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    print(f"{name} seed={seed}, parameters={sum(p.numel() for p in model.parameters())}")
    start = time.perf_counter()
    for step in range(1, steps + 1):
        x, target = sampler(batch, pairs, gen, device)
        logits = model(x)[:, -target.size(1):]
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"  step={step:4d} loss={loss.item():.5f}", flush=True)

    print(f"Training: {time.perf_counter() - start:.2f}s")
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save)
    rows = []
    for n in lengths:
        hits, count = evaluate(model, n, device, batches, sampler)
        print(f"  N={n}  {hits}/{count} = {hits/count:.2%}")
        rows.append(dict(method=name, seed=seed, steps=steps, train_pairs=pairs,
                         test_pairs=n, correct=hits, queries=count, accuracy=hits/count))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--methods", choices=list(METHODS), nargs="+", default=list(METHODS))
    parser.add_argument("--output", type=Path, default=Path("runs/baseline.csv"))
    parser.add_argument("--save", action="store_true", help="store weights in runs/")
    parser.add_argument("--smoke", action="store_true", help="quick pipeline check only")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(platform.python_version(), torch.__version__, args.device)
    if args.device == "cuda":
        print(torch.cuda.get_device_name())
    config = dict(steps=args.steps, device=args.device)
    if args.smoke:
        config.update(steps=2, batch=4, lengths=(4, 8), batches=1)
    rows = []
    for seed in args.seeds:
        for name in args.methods:
            path = Path(f"runs/{name}-{seed}.pt") if args.save else None
            rows.extend(run(name, METHODS[name], seed=seed, save=path, **config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
