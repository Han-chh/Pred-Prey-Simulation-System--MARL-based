"""
Dependencies:
- tensorboard
- matplotlib
- numpy

Usage:
  python graphing.py --logdir <merged_logdir> --outdir <graph_root> [--smooth N] [--format png] [--dpi 250]
"""
import argparse
import os
import re
from collections import defaultdict, deque

import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

INVALID_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|]')


def safe_filename(name: str) -> str:
    return INVALID_FILENAME_CHARS.sub('_', name)


def find_event_files(logdir):
    event_files = []
    for root, _, files in os.walk(logdir):
        for f in files:
            if f.startswith('events.out.tfevents'):
                event_files.append(os.path.join(root, f))
    return event_files


def load_scalars_for_run(event_file):
    ea = event_accumulator.EventAccumulator(event_file, size_guidance={'scalars': 0})
    ea.Reload()
    data = {}
    for tag in ea.Tags().get('scalars', []):
        data[tag] = ea.Scalars(tag)
    return data


def rolling_mean(values, window):
    if window <= 1:
        return values
    out = []
    q = deque()
    s = 0.0
    for v in values:
        q.append(v)
        s += v
        if len(q) > window:
            s -= q.popleft()
        out.append(s / len(q))
    return out


def plot_tag(tag, series_by_run, out_path, smooth, dpi, colors=None):
    plt.figure(figsize=(8, 4.8), dpi=dpi)
    for run_name, (steps, values) in series_by_run.items():
        steps = [s / 1000.0 for s in steps]
        if smooth and smooth > 1:
            values = rolling_mean(values, smooth)
        color = colors.get(run_name) if colors else None
        plt.plot(steps, values, linewidth=1.8, label=run_name, color=color)
    plt.title(tag)
    plt.xlabel('Step (k steps)')
    plt.ylabel(tag if tag else 'Value')
    plt.grid(True, linestyle='--', alpha=0.4)
    if len(series_by_run) > 1:
        plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logdir', default='/Users/hankchen/Desktop/code/final evaluation/graph/merged_logs')
    parser.add_argument('--outdir', default='/Users/hankchen/Desktop/code/final evaluation/graph/graph pngs')
    parser.add_argument('--smooth', type=int, default=0)
    parser.add_argument('--format', default='png')
    parser.add_argument('--dpi', type=int, default=250)
    args = parser.parse_args()

    event_files = find_event_files(args.logdir)
    if not event_files:
        print(f"[GRAPH] No event files found in {args.logdir}")
        return

    run_data = defaultdict(dict)  # run -> tag -> list of events
    run_names = set()
    for ef in event_files:
        run_dir = os.path.relpath(os.path.dirname(ef), args.logdir)
        run_name = run_dir if run_dir != '.' else 'root'
        run_names.add(run_name)
        scalars = load_scalars_for_run(ef)
        for tag, events in scalars.items():
            run_data[run_name][tag] = events

    tags = set()
    for run in run_data.values():
        tags.update(run.keys())

    print(f"[GRAPH] runs={len(run_names)}")
    print(f"[GRAPH] scalar_tags={len(tags)}")

    # Export per tag (no predator/prey merging)
    for tag in sorted(tags):
        series_by_run = {}
        for run_name, scalars in run_data.items():
            if tag not in scalars:
                continue
            events = scalars[tag]
            steps = [e.step for e in events]
            values = [e.value for e in events]
            series_by_run[run_name] = (steps, values)

        safe_tag = safe_filename(tag) if tag else 'value'
        out_path = os.path.join(args.outdir, safe_tag + f'.{args.format}')
        plot_tag(tag, series_by_run, out_path, args.smooth, args.dpi)
        print(f"[GRAPH] {tag} -> {out_path}")


if __name__ == '__main__':
    main()
