#!/usr/bin/env python3
"""
Plot prey energy intake rate and predator kill events per 100 steps (mean +/- 1 std).
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_runs(case_dir, filename, value_col):
  run_paths = sorted(glob.glob(os.path.join(case_dir, "run_*", filename)))
  runs = []
  for p in run_paths:
    df = pd.read_csv(p)
    if "step" not in df.columns or value_col not in df.columns:
      continue
    runs.append(df[["step", value_col]].copy())
  return runs


def align_runs(runs, value_col):
  if not runs:
    return None
  common_steps = set(runs[0]["step"].tolist())
  for df in runs[1:]:
    common_steps &= set(df["step"].tolist())
  common_steps = sorted(common_steps)
  if not common_steps:
    return None
  vals = []
  for df in runs:
    d = df.set_index("step").loc[common_steps]
    vals.append(d[value_col].to_numpy())
  return np.array(common_steps), np.stack(vals)


def plot_case(case_dir, label, out_dir):
  prey_runs = read_runs(case_dir, "prey_energy_intake.csv", "energy_intake")
  pred_runs = read_runs(case_dir, "predator_kill_events.csv", "kill_events")

  prey_aligned = align_runs(prey_runs, "energy_intake")
  pred_aligned = align_runs(pred_runs, "kill_events")

  if prey_aligned is not None:
    steps, arr = prey_aligned
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    plt.figure(figsize=(10, 5), dpi=250)
    plt.plot(steps, mean, color="blue", linewidth=1.8, label="Prey energy intake rate")
    plt.fill_between(steps, mean - std, mean + std, color="blue", alpha=0.2)
    plt.title(f"Prey Energy Intake Rate (per 100 steps) - {label}")
    plt.xlabel("Step")
    plt.ylabel("Energy Intake")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right")
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{label}_prey_energy_intake.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved {out_path}")
  else:
    print(f"[WARN] No prey energy intake data for {case_dir}")

  if pred_aligned is not None:
    steps, arr = pred_aligned
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    plt.figure(figsize=(10, 5), dpi=250)
    plt.plot(steps, mean, color="red", linewidth=1.8, label="Predator kill events")
    plt.fill_between(steps, mean - std, mean + std, color="red", alpha=0.2)
    # Trend line (linear fit)
    if len(steps) > 1:
      coeffs = np.polyfit(steps, mean, 1)
      trend = coeffs[0] * steps + coeffs[1]
      plt.plot(steps, trend, color="black", linestyle="--", linewidth=1.5, label="Trend line")
    plt.title(f"Predator Kill Events (per 100 steps) - {label}")
    plt.xlabel("Step")
    plt.ylabel("Kill Events")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right")
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{label}_predator_kill_events.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved {out_path}")
  else:
    print(f"[WARN] No predator kill events data for {case_dir}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", default="/Users/hankchen/Desktop/code/js/experiment/paired")
  ap.add_argument("--outdir", default="/Users/hankchen/Desktop/code/js/experiment/paired")
  args = ap.parse_args()

  cases = [
    ("paired_0M", "0M"),
    ("paired_24M", "24M"),
  ]
  for case, label in cases:
    case_dir = os.path.join(args.root, case)
    plot_case(case_dir, label, os.path.join(args.outdir, case))


if __name__ == "__main__":
  main()
