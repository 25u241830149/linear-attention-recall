"""Time one attention step with a fixed prefix and write a CSV and SVG."""

import argparse
import csv
import math
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from attention import elu_feature, linear_step


LENGTHS = (16, 64, 256, 1024, 4096, 16384)
BATCH, HEADS, DIM = 1, 4, 32
WARMUP, GROUPS, STEPS = 50, 60, 20
SEED = 42


def softmax_step(q, k, v, cache):
    """The active KV views contain the prefix and one writable slot."""
    keys, values = cache
    keys[:, :, -1].copy_(k)
    values[:, :, -1].copy_(v)
    # No future keys are present. A rectangular causal mask would hide history.
    y = F.scaled_dot_product_attention(q.unsqueeze(2), keys, values, is_causal=False)
    return y.squeeze(2), cache


def linear_prefix(k, v):
    """Reduce the history to the S and z expected by attention.linear_step."""
    features = elu_feature(k)
    return features.transpose(-1, -2) @ v, features.sum(dim=2)


def cache_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def measure(steps, device):
    """Each sample is the mean time per invocation in one synchronized group."""
    for step in steps.values():
        for _ in range(WARMUP):
            step()

    samples = {name: [] for name in steps}
    for i in range(GROUPS):
        # Alternate the first method to balance warm-cache and frequency effects.
        for name in (steps if i % 2 == 0 else reversed(steps)):
            step = steps[name]
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for _ in range(STEPS):
                step()
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter_ns() - start
            samples[name].append(elapsed / (STEPS * 1000))
    return samples


@torch.inference_mode()
def benchmark(length, device, generator):
    opts = dict(device=device, dtype=torch.float32, generator=generator)
    # One extra slot for this step. The two methods see exactly the same history.
    kv = tuple(torch.randn(BATCH, HEADS, length + 1, DIM, **opts) for _ in range(2))
    history = tuple(t[:, :, :length] for t in kv)
    state = linear_prefix(*history)
    q, k, v = (torch.randn(BATCH, HEADS, DIM, **opts) for _ in range(3))
    steps = {
        "softmax": lambda: softmax_step(q, k, v, kv),
        "elu": lambda: linear_step(q, k, v, state),
    }
    samples = measure(steps, device)
    rows = []
    for name, times in samples.items():
        _, updated = steps[name]()
        rows.append(dict(
            prefix_len=length, method=name,
            prefix_bytes=cache_bytes(history if name == "softmax" else state),
            cache_bytes=cache_bytes(updated),
            median_us=round(statistics.median(times), 4),
            p95_us=round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 4),
            device=device, dtype=str(q.dtype), threads=torch.get_num_threads(),
            batch=BATCH, heads=HEADS, d=DIM, dv=DIM, seed=SEED,
            warmup=WARMUP, groups=GROUPS, steps_per_group=STEPS,
            torch_version=torch.__version__,
        ))
    return rows


def write_svg(rows, path):
    """Plot the measured points on log axes without a plotting dependency."""
    colors = {"softmax": "#195ab3", "elu": "#b84b13"}
    lengths = sorted({r["prefix_len"] for r in rows})
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="480" viewBox="0 0 1120 480" '
        'font-family="Arial, sans-serif" font-size="15" fill="#172c42">',
        '<title>Single-token attention latency and persistent cache by prefix length</title>',
        '<rect width="1120" height="480" fill="white"/>',
    ]

    def label(x, y, text, anchor="start", size=15, weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
                   f'font-size="{size}" font-weight="{weight}">{text}</text>')

    label(30, 39, "Single-token attention", size=26, weight=700)
    label(30, 67, f'{rows[0]["device"].upper()}  /  FP32  /  B = {BATCH}  /  '
          f'H = {HEADS}  /  D = Dv = {DIM}  /  {rows[0]["threads"]} CPU thread')
    for x, method, title in [(740, "softmax", "Softmax + KV"), (920, "elu", "ELU+1 (S, z)")]:
        svg.append(f'<rect x="{x}" y="34" width="26" height="5" fill="{colors[method]}"/>')
        label(x + 35, 42, title, size=17, weight=600)

    for left, title, fields, divisor in [
        (82, "Step latency (µs)", ("median_us", "p95_us"), 1),
        (645, "Cache after the step (KiB)", ("cache_bytes",), 1024),
    ]:
        label(left, 119, title, size=19, weight=700)
        if len(fields) == 2:
            svg.append('<path d="M335 113h28" stroke="#172c42" stroke-width="2"/>')
            label(371, 119, "Median", size=14)
            svg.append('<path d="M443 113h28" stroke="#172c42" stroke-width="2" stroke-dasharray="6 5"/>')
            label(479, 119, "P95", size=14)
        logs = [math.log2(r[f] / divisor) for r in rows for f in fields]
        lo, hi = math.floor(min(logs)), math.ceil(max(logs))
        stride = max(1, math.ceil((hi - lo) / 6))

        def y(log_value):
            return round(383 - 225 * (log_value - lo) / max(hi - lo, 1), 2)

        xs = {n: left + 443 * i / max(1, len(lengths) - 1) for i, n in enumerate(lengths)}
        for power in range(lo, hi + 1, stride):
            py = y(power)
            label(left - 12, py + 5, f"{2**power:,}", "end", 14)
            svg.append(f'<path d="M{left} {py}h443" stroke="#d9e2eb"/>')
        for n, px in xs.items():
            label(px, 413, f"{n:,}", "middle", 14)
        label(left + 222, 451, "Prefix length (tokens)", "middle", 16)

        for method, color in colors.items():
            data = sorted((r for r in rows if r["method"] == method), key=lambda r: r["prefix_len"])
            for field in fields:
                points = [(xs[r["prefix_len"]], y(math.log2(r[field] / divisor))) for r in data]
                coords = " ".join(f"{px},{py}" for px, py in points)
                dash = ' stroke-dasharray="6 5"' if field == "p95_us" else ""
                svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                           f'stroke-width="2.6"{dash}/>')
                if not dash:
                    for px, py in points:
                        svg.append(f'<circle cx="{px}" cy="{py}" r="4.5" fill="{color}"/>')
                if field == "cache_bytes":
                    px, py = points[-1]
                    label(px, py - 14, f"{data[-1][field] / divisor:,g} KiB", "end", 15, 600)
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results/decode.csv"),
                        help="CSV file, with the SVG written alongside it")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(1)
    print(platform.python_version(), torch.__version__, args.device,
          torch.cuda.get_device_name() if args.device == "cuda" else platform.processor())
    generator = torch.Generator(device=args.device).manual_seed(SEED)
    rows = []
    for length in LENGTHS:
        rows.extend(benchmark(length, args.device, generator))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_svg(rows, args.output.with_suffix(".svg"))
    print(f"Wrote {args.output} and {args.output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
