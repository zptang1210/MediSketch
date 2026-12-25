#!/usr/bin/env python3
"""
Analyze experiment results across three strategies: bestOfN, self_reflection, hybrid_reflection.

Usage:
    python analyze_experiment_results.py <results_folder> [--output <output_csv>]

Example:
    python analyze_experiment_results.py self_reflection/results
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter


def load_experiment(subfolder_path):
    """Load args and results from an experiment subfolder."""
    subfolder_path = Path(subfolder_path)

    # Load args.json
    args_path = subfolder_path / 'args.json'
    if not args_path.exists():
        return None
    with open(args_path) as f:
        args = json.load(f)

    # Find results JSON file
    results_files = list(subfolder_path.glob('*_results.json'))
    if not results_files:
        return None
    results_path = results_files[0]
    with open(results_path) as f:
        results = json.load(f)

    return {'args': args, 'results': results, 'folder': subfolder_path.name}


def get_strategy_key(args):
    """
    Derive a strategy key (column name) from args.json fields.

    Uses the '_strategy' field for the strategy type, then appends numeric parameters:
    - bestOfN           → bestOfN_{num_candidates}_{critic_type}
    - hybrid_reflection → hybrid_reflection_{num_candidates}_{max_attempts}
    - self_reflection   → self_reflection_{max_attempts}
    """
    strategy = args['_strategy']
    if strategy == 'bestOfN':
        return f"bestOfN_{args['num_candidates']}_{args['critic_type']}"
    elif strategy == 'hybrid_reflection':
        return f"hybrid_reflection_{args['num_candidates']}_{args['max_attempts']}"
    elif strategy == 'self_reflection':
        return f"self_reflection_{args['max_attempts']}"
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def extract_cost_totals(cost_dict):
    """
    Sum total_tokens across all sub-dicts (edition, criticism, tiebreak...) and num_image_edited.
    Returns (total_tokens, total_num_image_edited).
    """
    if not cost_dict or not isinstance(cost_dict, dict):
        return 0, 0
    total_tokens = 0
    total_num_edited = 0
    for key, val in cost_dict.items():
        if isinstance(val, dict):
            total_tokens += val.get('total_tokens', 0) or 0
            total_num_edited += val.get('num_image_edited', 0) or 0
    return total_tokens, total_num_edited


def process_best_of_n(results):
    """
    For bestOfN: best candidate is the one with rank == 1.
    Cost is summed across ALL candidates.
    """
    scores = []
    total_tokens_list = []
    total_edited_list = []

    for case in results:
        candidates = case.get('candidates', [])
        if not candidates:
            print("↓Warning: case with empty candidates list, skipping.")
            continue

        # Find best candidate (rank 1)
        best = None
        for c in candidates:
            if c.get('rank') == 1:
                best = c
                break

        if best is None:
            print("↓Warning: case with no best candidate found, skipping.")
            continue

        jr = best.get('judge_results', {})
        score = jr.get('total_score') if isinstance(jr, dict) else None
        if score is not None:
            scores.append(score)
        else:
            print("↓Warning: best candidate missing judge_results or total_score, skipping score for this case.")

        # Sum costs across ALL candidates
        case_tokens = 0
        case_edited = 0
        for c in candidates:
            t, e = extract_cost_totals(c.get('cost'))
            case_tokens += t
            case_edited += e
        total_tokens_list.append(case_tokens)
        total_edited_list.append(case_edited)

    return scores, total_tokens_list, total_edited_list


def process_self_reflection(results):
    """
    For self_reflection: best is the attempt whose 'attempt' field == best_attempt.
    Cost is summed across ALL attempts in history.
    """
    scores = []
    total_tokens_list = []
    total_edited_list = []

    for case in results:
        history = case.get('self_reflection_history', [])
        best_attempt_id = case.get('best_attempt')

        if best_attempt_id is None or not history:
            print("↓Warning: case with missing best_attempt or empty history, skipping.")
            continue

        best = next((h for h in history if h.get('attempt') == best_attempt_id), None)
        if best is None:
            print("↓Warning: case with missing best_attempt or empty history, skipping.")
            continue
        jr = best.get('judge_results', {})
        score = jr.get('total_score') if isinstance(jr, dict) else None
        if score is not None:
            scores.append(score)
        else:
            print("↓Warning: best attempt missing judge_results or total_score, skipping score for this case.")
        # Sum costs across ALL attempts
        case_tokens = 0
        case_edited = 0
        for attempt in history:
            t, e = extract_cost_totals(attempt.get('cost'))
            case_tokens += t
            case_edited += e
        total_tokens_list.append(case_tokens)
        total_edited_list.append(case_edited)

    return scores, total_tokens_list, total_edited_list


def process_hybrid_reflection(results):
    """
    For hybrid_reflection: best is the attempt whose 'attempt' field == best_attempt.
    Cost is summed across ALL attempts in history.
    """
    scores = []
    total_tokens_list = []
    total_edited_list = []

    for case in results:
        history = case.get('hybrid_reflection_history', [])
        best_attempt_id = case.get('best_attempt')

        if best_attempt_id is None or not history:
            print("↓Warning: case with missing best_attempt or empty history, skipping.")
            continue

        best = next((h for h in history if h.get('attempt') == best_attempt_id), None)
        if best is None:
            print("↓Warning: case with missing best_attempt or empty history, skipping.")
            continue
        jr = best.get('judge_results', {})
        score = jr.get('total_score') if isinstance(jr, dict) else None
        if score is not None:
            scores.append(score)
        else:
            print("↓Warning: best attempt missing judge_results or total_score, skipping score for this case.")
        # Sum costs across ALL attempts
        case_tokens = 0
        case_edited = 0
        for attempt in history:
            t, e = extract_cost_totals(attempt.get('cost'))
            case_tokens += t
            case_edited += e
        total_tokens_list.append(case_tokens)
        total_edited_list.append(case_edited)

    return scores, total_tokens_list, total_edited_list


def k_formatter(x, pos):
    return f'{int(x/1000)}k' if x >= 1000 else str(int(x))


def plot_results(data, all_strategies, all_backends, output_dir):
    """Generate scatter plots: tokens vs score and edited images vs score."""
    import pandas as pd
    records = []
    for strategy in all_strategies:
        for backend in all_backends:
            entry = data[strategy].get(backend)
            if entry is None:
                continue
            records.append({
                'Model': backend,
                'Method': strategy,
                'Score': avg(entry['scores']),
                'Tokens': avg(entry['tokens']),
                'Edited_Images': avg(entry['edited']),
            })
    df = pd.DataFrame(records).dropna()

    sns.set_theme(style='whitegrid')
    models = all_backends  # keep the sorted order

    # Fix consistent color/marker mapping across subplots regardless of which
    # strategies are present in each one.
    colors = sns.color_palette('tab10', n_colors=len(all_strategies))
    palette = dict(zip(all_strategies, colors))

    def _scatter(ax, data_model, x, ylabel):
        sns.scatterplot(
            data=data_model, x=x, y='Score',
            hue='Method', style='Method', s=150, ax=ax,
            palette=palette,
            hue_order=all_strategies,
            style_order=all_strategies,
        )
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend().set_visible(False)

    # Figure 1: Tokens vs Score
    fig1, axes1 = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharex=True, sharey=True)
    if len(models) == 1:
        axes1 = [axes1]
    for ax, model in zip(axes1, models):
        data_model = df[df['Model'] == model]
        _scatter(ax, data_model, 'Tokens', 'Avg Judge Score' if ax is axes1[0] else '')
        ax.set_title(model, fontsize=14, fontweight='bold')
        ax.set_xlabel('Avg Total Tokens', fontsize=12)
        ax.xaxis.set_major_formatter(FuncFormatter(k_formatter))
        ax.tick_params(axis='x', rotation=45)
    # Build legend from the full dataset so all strategies always appear
    dummy_ax = axes1[0]
    handles, labels = dummy_ax.get_legend_handles_labels()
    fig1.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=len(all_strategies), fontsize=12)
    plt.tight_layout()
    fig1_path = output_dir / 'fig1_tokens_vs_score.png'
    fig1.savefig(fig1_path, bbox_inches='tight')
    plt.close(fig1)
    print(f'Figure saved: {fig1_path}')

    # Figure 2: Edited Images vs Score
    fig2, axes2 = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharex=True, sharey=True)
    if len(models) == 1:
        axes2 = [axes2]
    for ax, model in zip(axes2, models):
        data_model = df[df['Model'] == model]
        _scatter(ax, data_model, 'Edited_Images', 'Avg Judge Score' if ax is axes2[0] else '')
        ax.set_title(model, fontsize=14, fontweight='bold')
        ax.set_xlabel('Avg Num Edited Images', fontsize=12)
    handles2, labels2 = axes2[0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=len(all_strategies), fontsize=12)
    plt.tight_layout()
    fig2_path = output_dir / 'fig2_edited_images_vs_score.png'
    fig2.savefig(fig2_path, bbox_inches='tight')
    plt.close(fig2)
    print(f'Figure saved: {fig2_path}')


def avg(lst):
    return sum(lst) / len(lst) if lst else None


def fmt(val, decimals=2):
    if val is None:
        return 'N/A'
    return f'{val:.{decimals}f}'


def main():
    parser = argparse.ArgumentParser(description='Analyze experiment results across strategies.')
    parser.add_argument('results_folder', help='Path to folder containing experiment subfolders')
    parser.add_argument('--output', default=None, help='Output CSV path (default: <results_folder>/analysis.csv)')
    parser.add_argument('--plot', action='store_true', help='Whether to generate plots')
    parser.add_argument('--skip', nargs='+', default=[], metavar='STR',
                        help='Skip subfolders whose names contain any of these strings')
    args_cli = parser.parse_args()

    results_folder = Path(args_cli.results_folder)
    if not results_folder.exists():
        print(f'Error: folder {results_folder} does not exist.', file=sys.stderr)
        sys.exit(1)

    base_output = Path(args_cli.output) if args_cli.output else results_folder / 'analysis'
    score_path = base_output.parent / (base_output.stem + '_scores.csv')
    cost_path = base_output.parent / (base_output.stem + '_costs.csv')

    # Collect all experiments
    # data[strategy_key][backend_type] = {scores, tokens, edited}
    data = defaultdict(dict)

    subfolders = sorted([d for d in results_folder.iterdir() if d.is_dir()])
    print(f'Found {len(subfolders)} subfolders.')

    for subfolder in subfolders:
        if any(s in subfolder.name for s in args_cli.skip):
            print(f'  Skipping {subfolder.name} (matches --skip filter)')
            continue
        exp = load_experiment(subfolder)
        if exp is None:
            print(f'  Skipping {subfolder.name} (missing args.json or results file)')
            continue

        exp_args = exp['args']
        results = exp['results']
        folder_name = exp['folder']

        backend_type = exp_args.get('backend_type', 'unknown')
        strategy_key = get_strategy_key(exp_args)

        # Determine strategy type from args
        strategy = exp_args['_strategy']
        if strategy == 'bestOfN':
            scores, tokens, edited = process_best_of_n(results)
        elif strategy == 'self_reflection':
            scores, tokens, edited = process_self_reflection(results)
        elif strategy == 'hybrid_reflection':
            scores, tokens, edited = process_hybrid_reflection(results)
        else:
            print(f'  Unknown strategy "{strategy}" for {folder_name}, skipping.')
            continue

        print(f'  {folder_name}')
        print(f'    strategy={strategy_key}, backend={backend_type}')
        print(f'    cases={len(scores)}, avg_score={fmt(avg(scores))}, '
              f'avg_tokens={fmt(avg(tokens), 0)}, avg_edited={fmt(avg(edited), 2)}')

        data[strategy_key][backend_type] = {
            'scores': scores,
            'tokens': tokens,
            'edited': edited,
        }

    # Collect all strategies and backends
    all_strategies = sorted(data.keys())
    all_backends = sorted({b for strat in data.values() for b in strat.keys()})

    print(f'\nStrategies: {all_strategies}')
    print(f'Backends: {all_backends}')

    # Write scores CSV
    with open(score_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['backend_type'] + all_strategies)
        for backend in all_backends:
            row = [backend]
            for s in all_strategies:
                entry = data[s].get(backend)
                row.append(fmt(avg(entry['scores'])) if entry else 'N/A')
            writer.writerow(row)
    print(f'\nScores CSV written to: {score_path}')

    # Write costs CSV
    with open(cost_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['backend_type']
        for s in all_strategies:
            header += [f'{s}_avg_total_tokens', f'{s}_avg_num_edited_images']
        writer.writerow(header)
        for backend in all_backends:
            row = [backend]
            for s in all_strategies:
                entry = data[s].get(backend)
                if entry:
                    row.append(fmt(avg(entry['tokens']), 0))
                    row.append(fmt(avg(entry['edited']), 2))
                else:
                    row += ['N/A', 'N/A']
            writer.writerow(row)
    print(f'Costs CSV written to: {cost_path}')

    # Generate figures
    if args_cli.plot:
        print('\nGenerating plots...')
        plot_results(data, all_strategies, all_backends, base_output.parent)

    # Also print a human-readable score-only table
    print('\n=== Average Judge Total Score ===')
    col_w = 20
    header_line = f"{'backend':<20}" + ''.join(f'{s:<25}' for s in all_strategies)
    print(header_line)
    print('-' * len(header_line))
    for backend in all_backends:
        line = f'{backend:<20}'
        for s in all_strategies:
            entry = data[s].get(backend)
            val = fmt(avg(entry['scores'])) if entry else 'N/A'
            line += f'{val:<25}'
        print(line)

    print('\n=== Average Total Tokens ===')
    print(f"{'backend':<20}" + ''.join(f'{s:<25}' for s in all_strategies))
    print('-' * len(header_line))
    for backend in all_backends:
        line = f'{backend:<20}'
        for s in all_strategies:
            entry = data[s].get(backend)
            val = fmt(avg(entry['tokens']), 0) if entry else 'N/A'
            line += f'{val:<25}'
        print(line)

    print('\n=== Average Num Images Edited ===')
    print(f"{'backend':<20}" + ''.join(f'{s:<25}' for s in all_strategies))
    print('-' * len(header_line))
    for backend in all_backends:
        line = f'{backend:<20}'
        for s in all_strategies:
            entry = data[s].get(backend)
            val = fmt(avg(entry['edited']), 2) if entry else 'N/A'
            line += f'{val:<25}'
        print(line)


if __name__ == '__main__':
    main()
