"""
Dependencies:
- numpy
- matplotlib
- pandas
"""
import argparse
import os
import math
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

MODELS = ["0M", "4M", "8M", "12M", "16M", "20M", "24M"]


def two_sig_fig_max(x):
    if x <= 0:
        return 0
    exp = int(math.floor(math.log10(x)))
    base = x / (10 ** exp)
    if base <= 1:
        base = 1
    elif base <= 2:
        base = 2
    elif base <= 5:
        base = 5
    else:
        base = 10
    return int(base * (10 ** exp))


def load_csv(path):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def heatmap_single(values, labels, title, out_path, cmap="Oranges", vmin=0, vmax=None):
    fig, ax = plt.subplots(figsize=(8, 2.2), dpi=250)
    data = np.array([values])
    if vmin is not None:
        data = np.maximum(data, vmin)
    im = ax.imshow(data, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_yticks([0])
    ax.set_yticklabels([""])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_single_model(df, title, y_label, out_path):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=250)
    if df is not None and not df.empty:
        df = df.sort_values('step')
        steps = df['step'].values
        mean = df['mean'].values
        std = df['std'].values
        ax.plot(steps, mean, linewidth=1.8)
        ax.fill_between(steps, mean - std, mean + std, alpha=0.2)
    ax.set_title(title)
    ax.set_xlabel('Step')
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_mean_std(curves_by_model, title, y_label, out_path, show_legend=False):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=250)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i, (model, df) in enumerate(curves_by_model.items()):
        if df is None or df.empty:
            continue
        df = df.sort_values('step')
        steps = df['step'].values
        mean = df['mean'].values
        std = df['std'].values
        color = colors[i % len(colors)]
        ax.plot(steps, mean, color=color, linewidth=1.8, label=model)
        ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.2)
        ax.text(steps[-1], mean[-1], f" {model}", color=color, fontsize=8, va='center')
    ax.set_title(title)
    ax.set_xlabel('Step')
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle='--', alpha=0.4)
    if show_legend:
        ax.legend(loc='upper right', fontsize=8, frameon=True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def compute_mean_std(df, value_col):
    if df is None or df.empty:
        return None
    grouped = df.groupby('step')[value_col]
    out = grouped.agg(['mean', 'std']).reset_index()
    out['std'] = out['std'].fillna(0.0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='/Users/hankchen/Desktop/code/js/experiment/output')
    parser.add_argument('--outdir', default='/Users/hankchen/Desktop/code/js/experiment/graph/graph pngs')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    extinction_rates = []
    extinction_steps = []
    lunge_rate_pred = []
    lunge_rate_prey = []
    lunge_time_pred = []
    lunge_time_prey = []

    for model in MODELS:
        agg_path = os.path.join(args.input, model, 'aggregate_summary.json')
        if not os.path.exists(agg_path):
            extinction_rates.append(0)
            extinction_steps.append(0)
            lunge_rate_pred.append(0)
            lunge_rate_prey.append(0)
            lunge_time_pred.append(0)
            lunge_time_prey.append(0)
            continue
        with open(agg_path, 'r') as f:
            agg = json.load(f)
        extinction_rates.append(agg.get('extinctionRate', 0))
        extinction_steps.append(agg.get('avgExtinctionStep') or 0)
        lunge_rate_pred.append(agg.get('avgLungeRatePredPerK', 0))
        lunge_rate_prey.append(agg.get('avgLungeRatePreyPerK', 0))
        lunge_time_pred.append(agg.get('avgLungeTimePred', 0))
        lunge_time_prey.append(agg.get('avgLungeTimePrey', 0))

    heatmap_single(extinction_rates, MODELS, 'Extinction Rate', os.path.join(args.outdir, 'extinction_rate_heatmap.png'))
    heatmap_single(extinction_steps, MODELS, 'Average Extinction Step', os.path.join(args.outdir, 'extinction_step_heatmap.png'))

    # Use shared color scale for predator/prey lunge rate
    lunge_rate_pred_pos = [max(0, v) for v in lunge_rate_pred]
    lunge_rate_prey_pos = [max(0, v) for v in lunge_rate_prey]
    vmax_rate = max(lunge_rate_pred_pos + lunge_rate_prey_pos) if (lunge_rate_pred_pos + lunge_rate_prey_pos) else None
    heatmap_single(lunge_rate_pred_pos, MODELS, 'Predator Lunge Rate (per k steps)', os.path.join(args.outdir, 'lunge_rate_pred_heatmap.png'), vmin=0, vmax=vmax_rate)
    heatmap_single(lunge_rate_prey_pos, MODELS, 'Prey Lunge Rate (per k steps)', os.path.join(args.outdir, 'lunge_rate_prey_heatmap.png'), vmin=0, vmax=vmax_rate)

    # Lunge time scaling to milliseconds for visibility; share color scale and normalize predator
    lunge_time_pred_ms = [max(0, v) * 1000.0 for v in lunge_time_pred]
    lunge_time_prey_ms = [max(0, v) * 1000.0 for v in lunge_time_prey]
    if lunge_time_pred_ms:
        min_pred = min(lunge_time_pred_ms)
        max_pred = max(lunge_time_pred_ms)
        if max_pred > min_pred:
            lunge_time_pred_ms = [(x - min_pred) / (max_pred - min_pred) for x in lunge_time_pred_ms]
        else:
            lunge_time_pred_ms = [0 for _ in lunge_time_pred_ms]
    vmax_time = max(lunge_time_pred_ms + lunge_time_prey_ms) if (lunge_time_pred_ms + lunge_time_prey_ms) else None
    heatmap_single(lunge_time_pred_ms, MODELS, 'Predator Lunge Avg Time (normalized)', os.path.join(args.outdir, 'lunge_time_pred_heatmap.png'), vmin=0, vmax=vmax_time)
    heatmap_single(lunge_time_prey_ms, MODELS, 'Prey Lunge Avg Time (ms)', os.path.join(args.outdir, 'lunge_time_prey_heatmap.png'), vmin=0, vmax=vmax_time)

    # Natural growth curves
    nat_pred_curves = {}
    nat_prey_curves = {}
    max_step = 0
    for model in MODELS:
        pred_path = os.path.join(args.input, model, 'natural_growth_pred_all.csv')
        prey_path = os.path.join(args.input, model, 'natural_growth_prey_all.csv')
        pred_df = load_csv(pred_path)
        prey_df = load_csv(prey_path)
        nat_pred_curves[model] = compute_mean_std(pred_df, 'net_growth')
        nat_prey_curves[model] = compute_mean_std(prey_df, 'net_growth')
        for df in (nat_pred_curves[model], nat_prey_curves[model]):
            if df is not None and not df.empty:
                max_step = max(max_step, df['step'].max())

    max_step = two_sig_fig_max(max_step)
    for model, df in nat_pred_curves.items():
        if df is not None:
            nat_pred_curves[model] = df[df['step'] <= max_step]
    for model, df in nat_prey_curves.items():
        if df is not None:
            nat_prey_curves[model] = df[df['step'] <= max_step]

    # Natural growth combined plots (with legend)
    plot_mean_std(nat_pred_curves, 'Predator Natural Growth (per 100 steps)', 'Natural Growth (births - deaths)', os.path.join(args.outdir, 'natural_growth_pred.png'), show_legend=True)
    plot_mean_std(nat_prey_curves, 'Prey Natural Growth (per 100 steps)', 'Natural Growth (births - deaths)', os.path.join(args.outdir, 'natural_growth_prey.png'), show_legend=True)

    # Natural growth per-model plots
    for model, df in nat_pred_curves.items():
        plot_single_model(df, f'Predator Natural Growth (per 100 steps) - {model}', 'Natural Growth (births - deaths)', os.path.join(args.outdir, f'natural_growth_pred_{model}.png'))
    for model, df in nat_prey_curves.items():
        plot_single_model(df, f'Prey Natural Growth (per 100 steps) - {model}', 'Natural Growth (births - deaths)', os.path.join(args.outdir, f'natural_growth_prey_{model}.png'))

    # NND per-model plots
    nnd_pred_curves = {}
    nnd_prey_curves = {}
    max_step = 0
    for model in MODELS:
        nnd_path = os.path.join(args.input, model, 'avg_nnd_all.csv')
        df = load_csv(nnd_path)
        if df is None:
            nnd_pred_curves[model] = None
            nnd_prey_curves[model] = None
            continue
        if 'species' in df.columns:
            df_pred = df[df['species'] == 'predator']
            df_prey = df[df['species'] == 'prey']
            nnd_pred_curves[model] = compute_mean_std(df_pred, 'avg_nnd')
            nnd_prey_curves[model] = compute_mean_std(df_prey, 'avg_nnd')
        else:
            # Backward-compatible: only prey NND was recorded
            nnd_prey_curves[model] = compute_mean_std(df, 'avg_nnd')
            nnd_pred_curves[model] = None
        for dfx in (nnd_pred_curves[model], nnd_prey_curves[model]):
            if dfx is not None and not dfx.empty:
                max_step = max(max_step, dfx['step'].max())

    max_step = two_sig_fig_max(max_step)
    for model, df in nnd_pred_curves.items():
        if df is not None:
            nnd_pred_curves[model] = df[df['step'] <= max_step]
    for model, df in nnd_prey_curves.items():
        if df is not None:
            nnd_prey_curves[model] = df[df['step'] <= max_step]

    for model, df in nnd_pred_curves.items():
        plot_single_model(df, f'Predator Average NND (per 100 steps) - {model}', 'Average NND', os.path.join(args.outdir, f'avg_nnd_pred_{model}.png'))
    for model, df in nnd_prey_curves.items():
        plot_single_model(df, f'Prey Average NND (per 100 steps) - {model}', 'Average NND', os.path.join(args.outdir, f'avg_nnd_prey_{model}.png'))

    # Progress curves
    def load_progress(model):
        rows = []
        runs_dir = os.path.join(args.input, model, 'runs')
        if not os.path.isdir(runs_dir):
            return None
        for run_name in os.listdir(runs_dir):
            p = os.path.join(runs_dir, run_name, 'progress.csv')
            df = load_csv(p)
            if df is None:
                continue
            df['run'] = run_name
            rows.append(df)
        if not rows:
            return None
        return pd.concat(rows, ignore_index=True)

    chase_curves = {}
    evasion_curves = {}
    forage_curves = {}
    max_step = 0
    for model in MODELS:
        df = load_progress(model)
        if df is None:
            chase_curves[model] = None
            evasion_curves[model] = None
            forage_curves[model] = None
            continue
        chase_curves[model] = compute_mean_std(df, 'chase_progress_mean')
        evasion_curves[model] = compute_mean_std(df, 'evasion_progress_mean')
        forage_curves[model] = compute_mean_std(df, 'forage_progress_mean')
        for dfx in (chase_curves[model], evasion_curves[model], forage_curves[model]):
            if dfx is not None and not dfx.empty:
                max_step = max(max_step, dfx['step'].max())

    max_step = two_sig_fig_max(max_step)
    for model, df in chase_curves.items():
        if df is not None:
            chase_curves[model] = df[df['step'] <= max_step]
    for model, df in evasion_curves.items():
        if df is not None:
            evasion_curves[model] = df[df['step'] <= max_step]
    for model, df in forage_curves.items():
        if df is not None:
            forage_curves[model] = df[df['step'] <= max_step]

    # Progress per-model plots
    for model, df in chase_curves.items():
        plot_single_model(df, f'Predator Chase Progress Mean - {model}', 'Chase Progress Mean', os.path.join(args.outdir, f'chase_progress_mean_{model}.png'))
    for model, df in evasion_curves.items():
        plot_single_model(df, f'Prey Evasion Progress Mean - {model}', 'Evasion Progress Mean', os.path.join(args.outdir, f'evasion_progress_mean_{model}.png'))
    for model, df in forage_curves.items():
        plot_single_model(df, f'Prey Forage Progress Mean - {model}', 'Forage Progress Mean', os.path.join(args.outdir, f'forage_progress_mean_{model}.png'))


if __name__ == '__main__':
    main()
