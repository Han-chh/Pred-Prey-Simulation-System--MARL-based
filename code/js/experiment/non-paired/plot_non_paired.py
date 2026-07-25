"""
Dependencies:
- pandas
- matplotlib
- numpy
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_runs(case_dir):
    runs = []
    for name in os.listdir(case_dir):
        if not name.startswith('run_'):
            continue
        p = os.path.join(case_dir, name, 'progress.csv')
        if os.path.exists(p):
            df = pd.read_csv(p)
            df['run'] = name
            runs.append(df)
    if not runs:
        return None
    return pd.concat(runs, ignore_index=True)


def plot_progress(case_dir, title, out_path):
    df = load_runs(case_dir)
    if df is None or df.empty:
        return
    grouped = df.groupby('step')
    mean_chase = grouped['chase_progress_mean'].mean()
    std_chase = grouped['chase_progress_mean'].std().fillna(0)
    mean_evasion = grouped['evasion_progress_mean'].mean()
    std_evasion = grouped['evasion_progress_mean'].std().fillna(0)

    steps = mean_chase.index.values

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=250)
    ax.plot(steps, mean_chase.values, linewidth=1.8, label='Chase Progress Mean')
    ax.fill_between(steps, mean_chase.values - std_chase.values, mean_chase.values + std_chase.values, alpha=0.2)
    ax.plot(steps, mean_evasion.values, linewidth=1.8, label='Evasion Progress Mean')
    ax.fill_between(steps, mean_evasion.values - std_evasion.values, mean_evasion.values + std_evasion.values, alpha=0.2)

    ax.set_title(title)
    ax.set_xlabel('Step')
    ax.set_ylabel('Progress Mean')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right', fontsize=8, frameon=True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def main():
    root = '/Users/hankchen/Desktop/code/js/experiment/non-paired'

    cases = [
        ('prey0M-pred24M', 'Predator Chase Progress Mean - Prey 0M vs Pred 24M'),
        ('prey24M-pred0M', 'Predator Chase Progress Mean - Prey 24M vs Pred 0M'),
    ]

    for label, title in cases:
        case_dir = os.path.join(root, label)
        out_path = os.path.join(case_dir, 'progress_plot.png')
        plot_progress(case_dir, title, out_path)
        print(f"[PLOT] {out_path}")


if __name__ == '__main__':
    main()
