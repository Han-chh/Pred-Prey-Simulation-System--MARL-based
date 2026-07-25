#!/usr/bin/env python3
"""
Plot combined curves for kill events and prey energy intake across four cases:
0M-0M, 24M-24M, 0M-24M, 24M-0M.
"""
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt


def load_series(csv_path, value_col):
  df = pd.read_csv(csv_path)
  if df.empty or "step" not in df.columns or value_col not in df.columns:
    return None
  grouped = df.groupby("step")[value_col]
  mean = grouped.mean()
  std = grouped.std().fillna(0)
  return mean.index.to_numpy(), mean.to_numpy(), std.to_numpy()


def plot_combined(cases, value_col, title, ylabel, base_color, out_path):
  styles = [
    {"linestyle": "-", "marker": None},
    {"linestyle": "--", "marker": None},
    {"linestyle": "-", "marker": "s"},
    {"linestyle": "-", "marker": "^"},
  ]
  # Distinct colors per matchup (kept within red/blue families per chart)
  if base_color == "red":
    colors = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b"]
  else:
    colors = ["#1f77b4", "#17becf", "#2ca02c", "#bcbd22"]

  plt.figure(figsize=(10, 5), dpi=250)
  for idx, (label, csv_path) in enumerate(cases):
    series = load_series(csv_path, value_col)
    if series is None:
      print(f"[WARN] Missing or invalid data: {csv_path}")
      continue
    steps, mean, std = series
    style = styles[idx % len(styles)]
    color = colors[idx % len(colors)]
    plt.plot(
      steps,
      mean,
      color=color,
      linewidth=1.8,
      linestyle=style["linestyle"],
      marker=style["marker"],
      markersize=3 if style["marker"] else None,
      label=label,
    )
    plt.fill_between(steps, mean - std, mean + std, color=color, alpha=0.15)

  plt.title(title)
  plt.xlabel("Step")
  plt.ylabel(ylabel)
  plt.grid(True, alpha=0.3)
  plt.legend(loc="upper right")
  plt.tight_layout()
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  plt.savefig(out_path)
  plt.close()
  print(f"[OK] Saved {out_path}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--paired_root", default="/Users/hankchen/Desktop/code/js/experiment/paired")
  ap.add_argument("--non_paired_root", default="/Users/hankchen/Desktop/code/js/experiment/non-paired")
  ap.add_argument("--outdir", default="/Users/hankchen/Desktop/code/js/experiment/paired")
  args = ap.parse_args()

  cases_energy = [
    ("Prey 0M vs Pred 0M", os.path.join(args.paired_root, "paired_0M", "prey_energy_intake_all.csv")),
    ("Prey 24M vs Pred 24M", os.path.join(args.paired_root, "paired_24M", "prey_energy_intake_all.csv")),
    ("Prey 0M vs Pred 24M", os.path.join(args.non_paired_root, "prey0M-pred24M", "prey_energy_intake_all.csv")),
    ("Prey 24M vs Pred 0M", os.path.join(args.non_paired_root, "prey24M-pred0M", "prey_energy_intake_all.csv")),
  ]

  cases_kills = [
    ("Prey 0M vs Pred 0M", os.path.join(args.paired_root, "paired_0M", "predator_kill_events_all.csv")),
    ("Prey 24M vs Pred 24M", os.path.join(args.paired_root, "paired_24M", "predator_kill_events_all.csv")),
    ("Prey 0M vs Pred 24M", os.path.join(args.non_paired_root, "prey0M-pred24M", "predator_kill_events_all.csv")),
    ("Prey 24M vs Pred 0M", os.path.join(args.non_paired_root, "prey24M-pred0M", "predator_kill_events_all.csv")),
  ]

  plot_combined(
    cases_kills,
    "kill_events",
    "Predator Kill Events (per 100 steps)",
    "Kill Events",
    "red",
    os.path.join(args.outdir, "combined_kill_events.png"),
  )

  plot_combined(
    cases_energy,
    "energy_intake",
    "Prey Energy Intake (per 100 steps)",
    "Energy Intake",
    "blue",
    os.path.join(args.outdir, "combined_prey_energy_intake.png"),
  )


if __name__ == "__main__":
  main()
