#!/usr/bin/env python3
"""
Plot experiment results from CSV files produced by analyze_experiment_results.py.

Usage:
    python plot_experiment_results.py <analysis_dir> [--output <output_dir>]
    python plot_experiment_results.py <analysis_dir> --scores <scores_csv> --costs <costs_csv>

Example:
    python plot_experiment_results.py self_reflection/results
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter


def k_formatter(x, pos):
    return f'{int(x/1000)}k' if x >= 1000 else str(int(x))


def load_csvs(scores_path: Path, costs_path: Path) -> pd.DataFrame:
    """
    Merge scores and costs CSVs into a single tidy DataFrame with columns:
    Model, Method, Score, Tokens, Edited_Images
    """
    scores_df = pd.read_csv(scores_path)
    costs_df = pd.read_csv(costs_path)

    # scores_df: backend_type | strategy1 | strategy2 | ...
    scores_long = scores_df.melt(id_vars='backend_type', var_name='Method', value_name='Score')
    scores_long['Score'] = pd.to_numeric(scores_long['Score'], errors='coerce')

    # costs_df: backend_type | strategy1_avg_total_tokens | strategy1_avg_num_edited_images | ...
    token_cols = [c for c in costs_df.columns if c.endswith('_avg_total_tokens')]
    edited_cols = [c for c in costs_df.columns if c.endswith('_avg_num_edited_images')]

    # Reconstruct strategy name from column suffixes
    token_long = costs_df.melt(
        id_vars='backend_type', value_vars=token_cols,
        var_name='_col', value_name='Tokens'
    )
    token_long['Method'] = token_long['_col'].str.removesuffix('_avg_total_tokens')
    token_long['Tokens'] = pd.to_numeric(token_long['Tokens'], errors='coerce')
    token_long = token_long[['backend_type', 'Method', 'Tokens']]

    edited_long = costs_df.melt(
        id_vars='backend_type', value_vars=edited_cols,
        var_name='_col', value_name='Edited_Images'
    )
    edited_long['Method'] = edited_long['_col'].str.removesuffix('_avg_num_edited_images')
    edited_long['Edited_Images'] = pd.to_numeric(edited_long['Edited_Images'], errors='coerce')
    edited_long = edited_long[['backend_type', 'Method', 'Edited_Images']]

    df = scores_long.merge(token_long, on=['backend_type', 'Method'], how='outer')
    df = df.merge(edited_long, on=['backend_type', 'Method'], how='outer')
    df = df.rename(columns={'backend_type': 'Model'})
    df['Method'] = df['Method'].map(pretty_method)
    return df.dropna(subset=['Score'])


# Label mapping for strategy keys produced by analyze_experiment_results.py.
# Naming convention:
#   C = number of candidates   (#candidates)
#   A = number of attempts     (#attempts)
#
# hybrid_reflection_{num_candidates}_{max_attempts}  →  "Hybrid Reflection (C{a}, A{b})"
# self_reflection_{max_attempts}                     →  "Self Reflection (C1, A{x})"
# bestOfN_{num_candidates}_{critic_type}             →  kept as-is (no attempt dimension)
def pretty_method(key: str) -> str:
    """Convert a raw strategy key from the CSV into a human-readable label."""
    if key.startswith('hybrid_reflection_'):
        parts = key[len('hybrid_reflection_'):].split('_')
        if len(parts) >= 2:
            a, b = parts[0], parts[1]
            return f'Hybrid Reflection (C{a}, A{b})'
    elif key.startswith('self_reflection_'):
        x = key[len('self_reflection_'):]
        return f'Self Reflection (C1, A{x})'
    return key  # bestOfN and unknowns: return unchanged


MODEL_ORDER = [
    'qwen3.5-9b-thinking',
    'qwen3.5-27b-thinking',
    'gpt-5-nano',
    'gpt-5-mini',
    'gpt-5',
    'gpt-5.2',
]


def _method_sort_key(label: str):
    """Sort by the C number in the label; labels without C go last."""
    m = re.search(r'C(\d+)', label)
    return (0, int(m.group(1)), label) if m else (1, 0, label)


def plot_results(df: pd.DataFrame, output_dir: Path):
    """Generate scatter plots: tokens vs score and edited images vs score."""
    all_strategies = sorted(df['Method'].unique(), key=_method_sort_key)
    present = set(df['Model'].unique())
    all_models = [m for m in MODEL_ORDER if m in present]
    # append any models not in MODEL_ORDER, sorted, at the end
    all_models += sorted(present - set(MODEL_ORDER))

    sns.set_theme(style='whitegrid')
    colors = sns.color_palette('tab10', n_colors=len(all_strategies))
    palette = dict(zip(all_strategies, colors))

    def _scatter(ax, data_model, x, ylabel):
        sns.scatterplot(
            data=data_model, x=x, y='Score',
            hue='Method', style='Method', s=200, ax=ax,
            palette=palette,
            hue_order=all_strategies,
            style_order=all_strategies,
        )
        ax.set_ylabel(ylabel, fontsize=20)
        ax.legend().set_visible(False)

    # Figure 1: Tokens vs Score
    fig1, axes1 = plt.subplots(1, len(all_models), figsize=(5 * len(all_models), 5),
                                sharex=True, sharey=True)
    if len(all_models) == 1:
        axes1 = [axes1]
    for ax, model in zip(axes1, all_models):
        data_model = df[df['Model'] == model]
        _scatter(ax, data_model, 'Tokens', 'Avg Judge Score' if ax is axes1[0] else '')
        ax.set_title(model, fontsize=20, fontweight='bold')
        ax.set_xlabel('Avg Total Tokens', fontsize=20, labelpad=10)
        ax.xaxis.set_major_formatter(FuncFormatter(k_formatter))
        ax.tick_params(axis='x', rotation=45)
    handles, labels = axes1[0].get_legend_handles_labels()
    fig1.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.05),
                ncol=len(all_strategies), fontsize=18)
    plt.tight_layout()
    fig1_path = output_dir / 'fig1_tokens_vs_score.png'
    fig1.savefig(fig1_path, bbox_inches='tight')
    fig1.savefig(fig1_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig1)
    print(f'Figure saved: {fig1_path}')

    # Figure 2: Edited Images vs Score
    fig2, axes2 = plt.subplots(1, len(all_models), figsize=(5 * len(all_models), 5),
                                sharex=True, sharey=True)
    if len(all_models) == 1:
        axes2 = [axes2]
    for ax, model in zip(axes2, all_models):
        data_model = df[df['Model'] == model]
        _scatter(ax, data_model, 'Edited_Images', 'Avg Judge Score' if ax is axes2[0] else '')
        ax.set_title(model, fontsize=20, fontweight='bold')
        ax.set_xlabel('Avg Num Edited Images', fontsize=20, labelpad=10)
    handles2, labels2 = axes2[0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc='upper center', bbox_to_anchor=(0.5, -0.05),
                ncol=len(all_strategies), fontsize=18)
    plt.tight_layout()
    fig2_path = output_dir / 'fig2_edited_images_vs_score.png'
    fig2.savefig(fig2_path, bbox_inches='tight')
    fig2.savefig(fig2_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig2)
    print(f'Figure saved: {fig2_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot results from analyze_experiment_results.py CSVs.')
    parser.add_argument('analysis_dir', nargs='?', default=None,
                        help='Directory containing analysis_scores.csv and analysis_costs.csv')
    parser.add_argument('--scores', default=None, help='Path to scores CSV (overrides analysis_dir)')
    parser.add_argument('--costs', default=None, help='Path to costs CSV (overrides analysis_dir)')
    parser.add_argument('--output', default=None, help='Output directory for figures (default: same as CSV dir)')
    args = parser.parse_args()

    if args.scores and args.costs:
        scores_path = Path(args.scores)
        costs_path = Path(args.costs)
    elif args.analysis_dir:
        base = Path(args.analysis_dir)
        scores_path = base / 'analysis_scores.csv'
        costs_path = base / 'analysis_costs.csv'
    else:
        parser.error('Provide analysis_dir or both --scores and --costs.')

    for p in (scores_path, costs_path):
        if not p.exists():
            print(f'Error: file not found: {p}', file=sys.stderr)
            sys.exit(1)

    output_dir = Path(args.output) if args.output else scores_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading scores from: {scores_path}')
    print(f'Loading costs  from: {costs_path}')

    df = load_csvs(scores_path, costs_path)
    print(f'Loaded {len(df)} rows. Methods: {sorted(df["Method"].unique())}')
    print(f'Models: {sorted(df["Model"].unique())}')

    plot_results(df, output_dir)


if __name__ == '__main__':
    main()
