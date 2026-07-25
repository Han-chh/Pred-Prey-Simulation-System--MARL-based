#!/usr/bin/env python3
"""
Plot avg NND for prey/pred per case with mean +/- 1 std across runs.
"""
import argparse
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def read_runs(case_dir):
  run_paths = sorted(glob.glob(os.path.join(case_dir, "run_*", "progress.csv")))
  runs = []
  for p in run_paths:
    df = pd.read_csv(p)
    if "avg_nnd_prey" not in df.columns or "avg_nnd_pred" not in df.columns:
      continue
    runs.append(df[["step", "avg_nnd_prey", "avg_nnd_pred"]].copy())
  return runs


def align_runs(runs):
  if not runs:
    return None
  # Use intersection of steps
  common_steps = set(runs[0]["step"].tolist())
  for df in runs[1:]:
    common_steps &= set(df["step"].tolist())
  common_steps = sorted(common_steps)
  if not common_steps:
    return None
  prey = []
  pred = []
  for df in runs:
    d = df.set_index("step").loc[common_steps]
    prey.append(d["avg_nnd_prey"].to_numpy())
    pred.append(d["avg_nnd_pred"].to_numpy())
  return np.array(common_steps), np.stack(prey), np.stack(pred)


def plot_case(case_dir, out_path):
  runs = read_runs(case_dir)
  aligned = align_runs(runs)
  if aligned is None:
    print(f"[WARN] No NND data for {case_dir}")
    return
  steps, prey_arr, pred_arr = aligned
  prey_mean = prey_arr.mean(axis=0)
  prey_std = prey_arr.std(axis=0)
  pred_mean = pred_arr.mean(axis=0)
  pred_std = pred_arr.std(axis=0)

  plt.figure(figsize=(10, 5), dpi=250)
  plt.plot(steps, pred_mean, color="red", linewidth=1.8, label="Predator avg NND")
  plt.fill_between(steps, pred_mean - pred_std, pred_mean + pred_std, color="red", alpha=0.2)
  plt.plot(steps, prey_mean, color="blue", linewidth=1.8, label="Prey avg NND")
  plt.fill_between(steps, prey_mean - prey_std, prey_mean + prey_std, color="blue", alpha=0.2)
  plt.title("Average NND (per step)")
  plt.xlabel("Step")
  plt.ylabel("Average NND")
  plt.grid(True, alpha=0.3)
  plt.legend(loc="upper right")
  plt.tight_layout()

  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  plt.savefig(out_path)
  plt.close()
  print(f"[OK] Saved {out_path}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", default="/Users/hankchen/Desktop/code/js/experiment/non-paired")
  ap.add_argument("--outdir", default="/Users/hankchen/Desktop/code/js/experiment/non-paired")
  args = ap.parse_args()

  cases = ["prey0M-pred0M", "prey24M-pred24M"]
  for c in cases:
    case_dir = os.path.join(args.root, c)
    out_path = os.path.join(args.outdir, c, "avg_nnd_plot.png")
    plot_case(case_dir, out_path)


if __name__ == "__main__":
  main()
