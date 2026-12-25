#!/usr/bin/env python3
"""
Analyze how scores evolve as image generation budget increases.

Supports: bestOfN, self_reflection, hybrid_reflection strategies.

Usage:
    python budget_analysis.py <results_folder> [--output <output_csv>]

Example:
    python budget_analysis.py self_reflection/results
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.backend_factory import backend_factory
from judge.judge_drawing_instructions_by_scoring import judge_drawing_instructions_by_scoring


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_experiment(subfolder_path):
    """Load args and results from an experiment subfolder."""
    subfolder_path = Path(subfolder_path)

    args_path = subfolder_path / 'args.json'
    if not args_path.exists():
        return None
    with open(args_path) as f:
        args = json.load(f)

    results_files = list(subfolder_path.glob('*_results.json'))
    if not results_files:
        return None
    with open(results_files[0]) as f:
        results = json.load(f)

    return {'args': args, 'results': results, 'folder': subfolder_path.name}


# ---------------------------------------------------------------------------
# Selection logic (mirrors bestOfN_image_illustrative_answer_generator.py)
# ---------------------------------------------------------------------------

def _critic_score(candidate_idx, candidate):
    """Return critic total_score; raise if any expected field is missing."""
    cr = candidate.get('critic_results')
    if cr is None:
        raise ValueError(
            f"Candidate {candidate_idx}: 'critic_results' is missing."
        )
    if not isinstance(cr, dict):
        raise ValueError(
            f"Candidate {candidate_idx}: 'critic_results' is not a dict (got {type(cr).__name__})."
        )
    s = cr.get('total_score')
    if s is None:
        raise ValueError(
            f"Candidate {candidate_idx}: 'critic_results.total_score' is missing."
        )
    return s


def select_best_at_budget(candidates, budget, critic_backend, case, tiebreak_cache):
    """
    Simulate bestOfN selection restricted to the first `budget` candidates.
    When a tie occurs, tiebreak is computed fresh via `judge_drawing_instructions_by_scoring`
    (mirrors bestOfN_image_illustrative_answer_generator.py exactly).

    `tiebreak_cache` is a per-case dict (candidate_idx -> {'score': int, 'tokens': int})
    that persists across budget levels so each candidate's drawing instruction is judged
    at most once per case.

    Returns:
        best_idx        : index into candidates (0-based, within full list)
        tiebreak_tokens : total tokens spent on NEW tiebreak calls this budget level (0 if no tie)

    Raises:
        ValueError if any expected field is absent.
    """
    subset = candidates[:budget]

    # Score every candidate in the subset — raises on missing fields
    scored = [(i, _critic_score(i, c)) for i, c in enumerate(subset)]

    max_score = max(s for _, s in scored)
    tied = [i for i, s in scored if s == max_score]

    if len(tied) == 1:
        return tied[0], 0

    # Tiebreak: judge drawing instructions, using cache to avoid redundant API calls
    conv = case.get('conversation')
    if not conv or len(conv) < 2:
        raise ValueError("Case 'conversation' is missing or has fewer than 2 turns.")
    patient_last_message = conv[0]
    original_text_response = conv[1]
    report = case.get('medical_report')
    if report is None:
        raise ValueError("Case 'medical_report' is missing.")

    drawing_scores = {}
    tiebreak_tokens = 0
    for i in tied:
        if i in tiebreak_cache:
            drawing_scores[i] = tiebreak_cache[i]['score']
            tiebreak_tokens += tiebreak_cache[i]['tokens']
            print(f'        tiebreak candidate[{i}]: cache hit '
                  f'(score={tiebreak_cache[i]["score"]}, '
                  f'tokens={tiebreak_cache[i]["tokens"]})')
            continue

        drawing_instruction = subset[i].get('drawing_instruction')
        if drawing_instruction is None:
            raise ValueError(
                f"Candidate {i}: tied on critic score but 'drawing_instruction' is missing — "
                f"cannot break the tie."
            )
        token_usage_this_call = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        di_results = judge_drawing_instructions_by_scoring(
            critic_backend,
            drawing_instruction,
            report,
            original_text_response,
            patient_last_message,
            token_usage=token_usage_this_call,
        )
        if di_results is None:
            raise ValueError(
                f"Candidate {i}: judge_drawing_instructions_by_scoring returned None."
            )
        score = di_results.get('total_score')
        if score is None:
            raise ValueError(
                f"Candidate {i}: tiebreak judge result has no 'total_score'."
            )
        tiebreak_cache[i] = {'score': score, 'tokens': token_usage_this_call['total_tokens']}
        drawing_scores[i] = score
        tiebreak_tokens += token_usage_this_call['total_tokens']
        print(f'        tiebreak candidate[{i}]: score={score}, '
              f'tokens={token_usage_this_call["total_tokens"]}')

    best_idx = max(tied, key=lambda i: drawing_scores[i])
    return best_idx, tiebreak_tokens


# ---------------------------------------------------------------------------
# Token cost helpers
# ---------------------------------------------------------------------------

def _cost_tokens(candidate_idx, cost_key, cost_entry):
    """
    Extract total_tokens from a cost sub-dict (e.g. 'edition', 'criticism').
    Warns — but does not raise — if the entry or field is absent, because a
    zero-cost entry is unusual but not necessarily a fatal data error.
    """
    if cost_entry is None:
        print(f"  WARNING: candidate {candidate_idx}: cost['{cost_key}'] is missing; "
              f"treating as 0 tokens.", file=sys.stderr)
        return 0
    if not isinstance(cost_entry, dict):
        print(f"  WARNING: candidate {candidate_idx}: cost['{cost_key}'] is not a dict "
              f"(got {type(cost_entry).__name__}); treating as 0 tokens.", file=sys.stderr)
        return 0
    t = cost_entry.get('total_tokens')
    if t is None:
        print(f"  WARNING: candidate {candidate_idx}: cost['{cost_key}'].total_tokens is missing; "
              f"treating as 0 tokens.", file=sys.stderr)
        return 0
    return t


def compute_tokens_at_budget(candidates, budget, tiebreak_tokens):
    """
    Compute total token usage for a given budget.

    - Edition + criticism tokens are summed for all `budget` candidates (from stored data).
    - Tiebreak tokens come from a fresh recomputation (passed in directly).
    """
    subset = candidates[:budget]
    total = 0

    for i, c in enumerate(subset):
        cost = c.get('cost') or {}
        total += _cost_tokens(i, 'edition', cost.get('edition'))
        total += _cost_tokens(i, 'criticism', cost.get('criticism'))

    total += tiebreak_tokens
    return total


# ---------------------------------------------------------------------------
# self_reflection / hybrid_reflection shared helpers
# ---------------------------------------------------------------------------

def _attempt_critic_score(attempt_idx, attempt):
    """Return critic total_score from a history attempt entry; raise on missing fields."""
    cr = attempt.get('critic_results')
    if cr is None:
        raise ValueError(f"Attempt {attempt_idx}: 'critic_results' is missing.")
    if not isinstance(cr, dict):
        raise ValueError(
            f"Attempt {attempt_idx}: 'critic_results' is not a dict (got {type(cr).__name__})."
        )
    s = cr.get('total_score')
    if s is None:
        raise ValueError(f"Attempt {attempt_idx}: 'critic_results.total_score' is missing.")
    return s


def _attempt_judgement(attempt_idx, attempt):
    """Return critic judgement string from a history attempt entry; raise on missing fields."""
    cr = attempt.get('critic_results')
    if cr is None:
        raise ValueError(f"Attempt {attempt_idx}: 'critic_results' is missing.")
    if not isinstance(cr, dict):
        raise ValueError(
            f"Attempt {attempt_idx}: 'critic_results' is not a dict (got {type(cr).__name__})."
        )
    j = cr.get('judgement')
    if j is None:
        raise ValueError(f"Attempt {attempt_idx}: 'critic_results.judgement' is missing.")
    return j


def _attempt_judge_score(attempt_idx, attempt):
    """Return judge_results.total_score from a history attempt; raise on missing fields."""
    jr = attempt.get('judge_results')
    if jr is None:
        raise ValueError(f"Attempt {attempt_idx}: 'judge_results' is missing.")
    if not isinstance(jr, dict):
        raise ValueError(
            f"Attempt {attempt_idx}: 'judge_results' is not a dict (got {type(jr).__name__})."
        )
    s = jr.get('total_score')
    if s is None:
        raise ValueError(f"Attempt {attempt_idx}: 'judge_results.total_score' is missing.")
    return s


def select_best_attempt_at_budget(history, budget):
    """
    Simulate self_reflection / hybrid_reflection selection restricted to the first
    `budget` attempts.  Mirrors the generator logic exactly:
      - If any attempt passes critique (first such attempt), that is the best.
        The process would have stopped there, so only attempts up to that index ran.
      - Otherwise, pick the attempt with the highest critic total_score (first wins on tie).
        All `budget` attempts ran.

    Returns:
        best_attempt_idx : 0-based index into history
        last_run_idx     : last attempt index that would actually have been executed
    """
    subset = history[:budget]

    # Walk forward: stop at first passing attempt
    for i, h in enumerate(subset):
        if _attempt_judgement(i, h) == 'pass':
            return i, i

    # No pass in budget — pick highest critic score (first wins on tie via strict >)
    best_idx = 0
    best_score = _attempt_critic_score(0, subset[0])
    for i in range(1, len(subset)):
        s = _attempt_critic_score(i, subset[i])
        if s > best_score:
            best_score = s
            best_idx = i

    return best_idx, budget - 1


def compute_attempt_tokens(history, last_run_idx):
    """
    Sum edition + criticism tokens for attempts 0 .. last_run_idx (inclusive).
    Uses stored cost data (no new API calls needed for these strategies).
    """
    total = 0
    for i in range(last_run_idx + 1):
        cost = history[i].get('cost') or {}
        total += _cost_tokens(i, 'edition',   cost.get('edition'))
        total += _cost_tokens(i, 'criticism', cost.get('criticism'))
    return total


# ---------------------------------------------------------------------------
# self_reflection budget analysis
# ---------------------------------------------------------------------------

def process_self_reflection_budget(results, max_attempts, carry_passed=False):
    """
    For each case and each budget level (1 … max_attempts), simulate the
    self_reflection selection and record score + token cost.

    carry_passed : if True, cases that passed critique before `budget` are still
                  included at all subsequent budgets using their final score/tokens.
                  If False (default), such cases are dropped from the average once
                  their history is exhausted.

    Returns:
        budget_data : dict  budget -> {'scores': [...], 'tokens': [...]}
    """
    budget_data = {b: {'scores': [], 'tokens': [], 'num_survived': 0}
                   for b in range(1, max_attempts + 1)}
    n_cases = len(results)

    for case_idx, case in enumerate(results):
        print(f'    case {case_idx + 1}/{n_cases}')
        history = case.get('self_reflection_history')
        if not history:
            raise ValueError(f"case {case_idx}: 'self_reflection_history' is empty or missing.")

        carried_score = None   # set once the case has exhausted its history
        carried_tokens = None

        for budget in range(1, max_attempts + 1):
            if budget > len(history):
                if carry_passed and carried_score is not None:
                    print(f'      budget={budget:2d}: already passed, carrying forward '
                          f'score={carried_score}, tokens={carried_tokens}')
                    budget_data[budget]['scores'].append(carried_score)
                    budget_data[budget]['tokens'].append(carried_tokens)
                    # num_survived NOT incremented — this case did not run to this budget
                else:
                    print(f'      budget={budget:2d}: only {len(history)} attempts stored, stopping.')
                    break
                continue

            try:
                best_idx, last_run = select_best_attempt_at_budget(history, budget)
            except ValueError as e:
                raise ValueError(f"case {case_idx}, budget {budget}: {e}") from e

            try:
                score = _attempt_judge_score(best_idx, history[best_idx])
            except ValueError as e:
                raise ValueError(f"case {case_idx}, budget {budget}: {e}") from e

            tokens = compute_attempt_tokens(history, last_run)

            passed_note = ' [passed]' if last_run < budget - 1 else ''
            print(f'      budget={budget:2d}: best=attempt[{best_idx}], '
                  f'score={score}, tokens={tokens}{passed_note}')

            budget_data[budget]['scores'].append(score)
            budget_data[budget]['tokens'].append(tokens)
            budget_data[budget]['num_survived'] += 1

            # Record final result the moment the process would have stopped
            if last_run < budget - 1 or budget == len(history):
                carried_score = score
                carried_tokens = tokens

    return budget_data


# ---------------------------------------------------------------------------
# hybrid_reflection budget analysis
# ---------------------------------------------------------------------------

def process_hybrid_reflection_budget(results, max_attempts, num_candidates, carry_passed=False):
    """
    For each case, simulate hybrid_reflection selection at budgets that are
    multiples of num_candidates (num_candidates, 2*num_candidates, …).

    Each attempt internally ran `num_candidates` candidates; the stored `cost`
    already covers edition + criticism for all of them.

    carry_passed : if True, cases that passed critique before the current budget
                  are still included using their final score/tokens.

    Returns:
        budget_data : dict  budget -> {'scores': [...], 'tokens': [...]}
                     (keyed by total image-budget, i.e. n_attempts * num_candidates)
    """
    valid_budgets = [n * num_candidates for n in range(1, max_attempts + 1)]
    budget_data = {b: {'scores': [], 'tokens': [], 'num_survived': 0} for b in valid_budgets}
    n_cases = len(results)

    for case_idx, case in enumerate(results):
        print(f'    case {case_idx + 1}/{n_cases}')
        history = case.get('hybrid_reflection_history')
        if not history:
            raise ValueError(f"case {case_idx}: 'hybrid_reflection_history' is empty or missing.")

        carried_score = None
        carried_tokens = None

        for n_attempts in range(1, max_attempts + 1):
            budget = n_attempts * num_candidates
            if n_attempts > len(history):
                if carry_passed and carried_score is not None:
                    print(f'      budget={budget:2d} (n_attempts={n_attempts}): '
                          f'already passed, carrying forward '
                          f'score={carried_score}, tokens={carried_tokens}')
                    budget_data[budget]['scores'].append(carried_score)
                    budget_data[budget]['tokens'].append(carried_tokens)
                    # num_survived NOT incremented
                else:
                    print(f'      budget={budget:2d} (n_attempts={n_attempts}): '
                          f'only {len(history)} attempts stored, stopping.')
                    break
                continue

            try:
                best_idx, last_run = select_best_attempt_at_budget(history, n_attempts)
            except ValueError as e:
                raise ValueError(f"case {case_idx}, budget {budget}: {e}") from e

            try:
                score = _attempt_judge_score(best_idx, history[best_idx])
            except ValueError as e:
                raise ValueError(f"case {case_idx}, budget {budget}: {e}") from e

            tokens = compute_attempt_tokens(history, last_run)

            passed_note = ' [passed]' if last_run < n_attempts - 1 else ''
            print(f'      budget={budget:2d} (n_attempts={n_attempts}): '
                  f'best=attempt[{best_idx}], score={score}, tokens={tokens}{passed_note}')

            budget_data[budget]['scores'].append(score)
            budget_data[budget]['tokens'].append(tokens)
            budget_data[budget]['num_survived'] += 1

            if last_run < n_attempts - 1 or n_attempts == len(history):
                carried_score = score
                carried_tokens = tokens

    return budget_data


# ---------------------------------------------------------------------------
# bestOfN budget analysis
# ---------------------------------------------------------------------------

def process_best_of_n_budget(results, num_candidates, critic_backend):
    """
    For each case and each budget level (1 … num_candidates), simulate
    the bestOfN selection and record score + token cost.

    Tiebreaks are recomputed fresh via the critic_backend.

    Returns:
        budget_data : dict  budget -> {'scores': [...], 'tokens': [...]}
    """
    budget_data = {b: {'scores': [], 'tokens': []} for b in range(1, num_candidates + 1)}
    n_cases = len(results)

    for case_idx, case in enumerate(results):
        print(f'    case {case_idx + 1}/{n_cases}')
        candidates = case.get('candidates', [])
        if not candidates:
            raise ValueError(f"case {case_idx}: 'candidates' is empty or missing.")

        # Per-case cache: candidate_idx -> {'score': int, 'tokens': int}
        # Persists across budget levels so each drawing instruction is judged at most once.
        tiebreak_cache = {}

        for budget in range(1, num_candidates + 1):
            if budget > len(candidates):
                print(f'      budget={budget:2d}: only {len(candidates)} candidates stored, stopping.')
                break

            try:
                best_idx, tiebreak_tokens = select_best_at_budget(
                    candidates, budget, critic_backend, case, tiebreak_cache
                )
            except ValueError as e:
                raise ValueError(f"case {case_idx}, budget {budget}: {e}") from e

            best = candidates[best_idx]
            jr = best.get('judge_results')
            if jr is None:
                raise ValueError(
                    f"case {case_idx}, budget {budget}: best candidate {best_idx} "
                    f"has no 'judge_results'."
                )
            if not isinstance(jr, dict):
                raise ValueError(
                    f"case {case_idx}, budget {budget}: best candidate {best_idx} "
                    f"'judge_results' is not a dict (got {type(jr).__name__})."
                )
            score = jr.get('total_score')
            if score is None:
                raise ValueError(
                    f"case {case_idx}, budget {budget}: best candidate {best_idx} "
                    f"'judge_results.total_score' is missing."
                )

            tokens = compute_tokens_at_budget(candidates, budget, tiebreak_tokens)

            tiebreak_note = (f', tiebreak={tiebreak_tokens} tokens'
                             if tiebreak_tokens > 0 else '')
            print(f'      budget={budget:2d}: best=candidate[{best_idx}], '
                  f'score={score}, tokens={tokens}{tiebreak_note}')

            budget_data[budget]['scores'].append(score)
            budget_data[budget]['tokens'].append(tokens)

    return budget_data


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def avg(lst):
    return sum(lst) / len(lst) if lst else None


def fmt(val, decimals=2):
    if val is None:
        return 'N/A'
    return f'{val:.{decimals}f}'


def _merge_budget_data(all_data, key, budget_data):
    """Merge budget_data into all_data[key], concatenating per-budget lists."""
    if key not in all_data:
        all_data[key] = budget_data
    else:
        for b, d in budget_data.items():
            all_data[key].setdefault(b, {'scores': [], 'tokens': [], 'num_survived': 0})
            all_data[key][b]['scores'].extend(d['scores'])
            all_data[key][b]['tokens'].extend(d['tokens'])
            all_data[key][b]['num_survived'] = (
                all_data[key][b].get('num_survived', 0) + d.get('num_survived', 0)
            )


def _print_budget_summary(budget_data):
    print(f'    --- summary ---')
    for b in sorted(budget_data.keys()):
        d = budget_data[b]
        if not d['scores']:
            continue
        num_survived = d.get('num_survived', len(d['scores']))
        print(f'      budget={b:2d}: survived={num_survived}, total={len(d["scores"])}, '
              f'avg_score={fmt(avg(d["scores"]))}, '
              f'avg_tokens={fmt(avg(d["tokens"]), 0)}')


def _write_csv(csv_path, all_data, key_col='backend', skip_invalid=False):
    """Write a long-format CSV with one row per (key, budget).

    skip_invalid : if True, only write rows for budgets that exist in each key's
                  own budget_data (omits N/A rows for budgets that are invalid for
                  a given key, e.g. non-multiples of num_candidates in hybrid_reflection).
    """
    all_budgets = sorted({b for bd in all_data.values() for b in bd.keys()})
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([key_col, 'budget', 'num_cases', 'avg_judge_score', 'avg_total_tokens'])
        for key in sorted(all_data.keys(), key=str):
            for b in all_budgets:
                if skip_invalid and b not in all_data[key]:
                    continue
                d = all_data[key].get(b, {'scores': [], 'tokens': [], 'num_survived': 0})
                num_cases = d.get('num_survived', len(d['scores']))
                writer.writerow([
                    key, b,
                    num_cases,
                    fmt(avg(d['scores'])),
                    fmt(avg(d['tokens']), 0),
                ])
    print(f'\nCSV written to: {csv_path}')


def _print_table(title, all_data, key_col='backend', skip_invalid=False):
    """Print human-readable score and token tables."""
    all_budgets = sorted({b for bd in all_data.values() for b in bd.keys()})
    all_keys = sorted(all_data.keys(), key=str)
    key_w = max(len(str(k)) for k in all_keys) + 2

    print(f'\n=== Average Judge Score by Budget ({title}) ===')
    header = f'{key_col:<{key_w}}' + ''.join(f'budget={b:<6}' for b in all_budgets)
    print(header)
    print('-' * len(header))
    for key in all_keys:
        line = f'{str(key):<{key_w}}'
        for b in all_budgets:
            if skip_invalid and b not in all_data[key]:
                line += f'{"---":<12}'
            else:
                d = all_data[key].get(b, {'scores': []})
                line += f'{fmt(avg(d["scores"])):<12}'
        print(line)

    print(f'\n=== Average Total Tokens by Budget ({title}) ===')
    print(f'{key_col:<{key_w}}' + ''.join(f'budget={b:<6}' for b in all_budgets))
    print('-' * len(header))
    for key in all_keys:
        line = f'{str(key):<{key_w}}'
        for b in all_budgets:
            if skip_invalid and b not in all_data[key]:
                line += f'{"---":<12}'
            else:
                d = all_data[key].get(b, {'tokens': []})
                line += f'{fmt(avg(d["tokens"]), 0):<12}'
        print(line)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Analyze score / token-cost evolution as image budget increases.')
    parser.add_argument('results_folder', help='Path to folder containing experiment subfolders')
    parser.add_argument('--strategy', required=True,
                        choices=['bestOfN', 'self_reflection', 'hybrid_reflection'],
                        help='Which strategy to analyze.')
    parser.add_argument('--output', default=None,
                        help='Output CSV path prefix (default: <results_folder>/budget_analysis)')
    parser.add_argument('--carry_passed', action='store_true',
                        help='(self_reflection / hybrid_reflection only) '
                             'Include cases that already passed critique in the average '
                             'at larger budgets, using their final score and token cost. '
                             'By default such cases are excluded once their history ends.')
    args_cli = parser.parse_args()
    target_strategy = args_cli.strategy
    carry_passed = args_cli.carry_passed

    results_folder = Path(args_cli.results_folder)
    if not results_folder.exists():
        print(f'Error: folder {results_folder} does not exist.', file=sys.stderr)
        sys.exit(1)

    base_output = Path(args_cli.output) if args_cli.output else results_folder / 'budget_analysis'

    subfolders = sorted([d for d in results_folder.iterdir() if d.is_dir()])
    print(f'Found {len(subfolders)} subfolders.')

    # backend -> {budget -> {scores, tokens}}
    all_data_bon  = {}
    all_data_sr   = {}
    # (backend, num_candidates) -> {budget -> {scores, tokens}}
    all_data_hr   = {}

    for subfolder in subfolders:
        exp = load_experiment(subfolder)
        if exp is None:
            print(f'  Skipping {subfolder.name} (missing args.json or results file)')
            continue

        exp_args = exp['args']
        strategy = exp_args.get('_strategy')

        if strategy != target_strategy:
            print(f'  Skipping {subfolder.name} (strategy={strategy})')
            continue

        # ── bestOfN ──────────────────────────────────────────────────────────
        if strategy == 'bestOfN':
            backend = exp_args.get('backend_type', 'unknown')
            num_candidates = exp_args.get('num_candidates')
            if num_candidates is None:
                raise ValueError(f"[{subfolder.name}] 'num_candidates' is missing from args.json.")

            critic_backend_type = exp_args.get('critic_backend_type')
            if critic_backend_type is None:
                raise ValueError(
                    f"[{subfolder.name}] 'critic_backend_type' is missing from args.json."
                )
            critic_backend = backend_factory(critic_backend_type)

            print(f'  [{strategy}] {subfolder.name}')
            print(f'    backend={backend}, critic_backend={critic_backend_type}, '
                  f'num_candidates={num_candidates}')

            try:
                budget_data = process_best_of_n_budget(exp['results'], num_candidates, critic_backend)
            except ValueError as e:
                raise ValueError(f"[{subfolder.name}] {e}") from e

            _merge_budget_data(all_data_bon, backend, budget_data)
            _print_budget_summary(budget_data)

        # ── self_reflection ───────────────────────────────────────────────────
        elif strategy == 'self_reflection':
            backend = exp_args.get('backend_type', 'unknown')
            max_attempts = exp_args.get('max_attempts')
            if max_attempts is None:
                raise ValueError(f"[{subfolder.name}] 'max_attempts' is missing from args.json.")
            critic_backend_type = exp_args.get('critic_backend_type', 'unknown')

            print(f'  [{strategy}] {subfolder.name}')
            print(f'    backend={backend}, critic_backend={critic_backend_type}, '
                  f'max_attempts={max_attempts}')

            try:
                budget_data = process_self_reflection_budget(exp['results'], max_attempts,
                                                             carry_passed=carry_passed)
            except ValueError as e:
                raise ValueError(f"[{subfolder.name}] {e}") from e

            _merge_budget_data(all_data_sr, backend, budget_data)
            _print_budget_summary(budget_data)

        # ── hybrid_reflection ─────────────────────────────────────────────────
        elif strategy == 'hybrid_reflection':
            backend = exp_args.get('backend_type', 'unknown')
            max_attempts = exp_args.get('max_attempts')
            num_candidates = exp_args.get('num_candidates')
            if max_attempts is None:
                raise ValueError(f"[{subfolder.name}] 'max_attempts' is missing from args.json.")
            if num_candidates is None:
                raise ValueError(f"[{subfolder.name}] 'num_candidates' is missing from args.json.")
            critic_backend_type = exp_args.get('critic_backend_type', 'unknown')

            print(f'  [{strategy}] {subfolder.name}')
            print(f'    backend={backend}, critic_backend={critic_backend_type}, '
                  f'max_attempts={max_attempts}, num_candidates={num_candidates}')

            try:
                budget_data = process_hybrid_reflection_budget(
                    exp['results'], max_attempts, num_candidates,
                    carry_passed=carry_passed
                )
            except ValueError as e:
                raise ValueError(f"[{subfolder.name}] {e}") from e

            hr_key = (backend, num_candidates, max_attempts)
            _merge_budget_data(all_data_hr, hr_key, budget_data)
            _print_budget_summary(budget_data)

        else:
            print(f'  Unknown strategy "{strategy}" for {subfolder.name}, skipping.')

    # ── Write CSV and print table for the selected strategy ──────────────────
    carry_suffix = '_carryPassed' if carry_passed else ''

    if target_strategy == 'bestOfN':
        if all_data_bon:
            csv_path = base_output.parent / (base_output.stem + '_bestOfN.csv')
            _write_csv(csv_path, all_data_bon, key_col='backend')
            _print_table('bestOfN', all_data_bon, key_col='backend')
        else:
            print('No bestOfN experiments found.')

    elif target_strategy == 'self_reflection':
        if all_data_sr:
            csv_path = base_output.parent / (base_output.stem + f'_selfReflection{carry_suffix}.csv')
            _write_csv(csv_path, all_data_sr, key_col='backend')
            _print_table('self_reflection', all_data_sr, key_col='backend')
        else:
            print('No self_reflection experiments found.')

    elif target_strategy == 'hybrid_reflection':
        if all_data_hr:
            csv_path = base_output.parent / (base_output.stem + f'_hybridReflection{carry_suffix}.csv')
            _write_csv(csv_path, all_data_hr, key_col='(backend,num_candidates,max_attempts)',
                       skip_invalid=True)
            _print_table('hybrid_reflection', all_data_hr, key_col='(backend,num_candidates,max_attempts)',
                         skip_invalid=True)
        else:
            print('No hybrid_reflection experiments found.')


if __name__ == '__main__':
    main()
