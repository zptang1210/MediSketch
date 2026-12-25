"""
Analyze rubric scores across experiment subfolders.

Usage:
    python self_reflection/analyze_rubric_scores.py <results_dir>

Example:
    python self_reflection/analyze_rubric_scores.py self_reflection/results

Outputs two CSVs in the results_dir:
    - rubric_scores_by_model.csv   (rows grouped by model)
    - rubric_scores_by_strategy.csv (rows grouped by strategy)
"""

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

RUBRIC_GROUPS = [str(i) for i in range(1, 10)]  # '1' through '9'


def make_strategy_label(args: dict) -> str:
    strategy = args.get("_strategy", "unknown")
    if strategy == "bestOfN":
        n = args.get("num_candidates", "?")
        return f"bestOfN_N{n}"
    elif strategy == "self_reflection":
        n = args.get("max_attempts", "?")
        return f"self_reflection_N{n}"
    elif strategy == "hybrid_reflection":
        nc = args.get("num_candidates", "?")
        na = args.get("max_attempts", "?")
        label = f"hybrid_reflection_{nc}x{na}"
        if args.get("max_edit_image_attempts_before_failure", 3) == 0:
            label += "_noreset"
        return label
    return strategy


def get_best_judge_results(case: dict, strategy: str) -> dict | None:
    """Return the judge_results dict for the best result in a case."""
    if strategy == "bestOfN":
        candidates = case.get("candidates", [])
        for cand in candidates:
            if cand.get("rank") == 1:
                return cand.get("judge_results")
        return None

    elif strategy == "self_reflection":
        best_attempt = case.get("best_attempt")
        if best_attempt is None:
            return None
        history = case.get("self_reflection_history", [])
        for attempt in history:
            if attempt.get("attempt") == best_attempt:
                return attempt.get("judge_results")
        return None

    elif strategy == "hybrid_reflection":
        best_attempt = case.get("best_attempt")
        if best_attempt is None:
            return None
        history = case.get("hybrid_reflection_history", [])
        for attempt in history:
            if attempt.get("attempt") == best_attempt:
                # judge_results is directly on the attempt object
                return attempt.get("judge_results")
        return None

    return None


def compute_rubric_scores(judge_results: dict, use_rate: bool = False) -> dict:
    """
    Given judge_results, compute per-rubric-group scores and total_score.

    Default (use_rate=False):
        score = sum of points for all sub-rubrics in the group

    With use_rate=True:
        score = (number of passing sub-rubrics) / (total sub-rubrics in group)
        i.e. the pass rate for that rubric group

    total_score is taken directly from judge_results.
    """
    group_pass = defaultdict(int)
    group_total = defaultdict(int)
    for ev in judge_results.get("criteria_evaluation", []):
        criteria = ev.get("criteria", "")
        group = criteria.split(".")[0]  # '1' from '1.1', etc.
        group_total[group] += 1
        group_pass[group] += ev.get("points", 0)
    if use_rate:
        group_scores = {g: group_pass[g] / group_total[g] for g in group_total}
    else:
        group_scores = {g: group_pass[g] for g in group_total}
    total_score = judge_results.get("total_score", sum(group_pass.values()))
    return {"groups": group_scores, "total_score": total_score}


def sum_cost(cost: dict | None) -> tuple[int, int]:
    """
    Sum total_tokens and num_image_edited across all sub-dicts in a cost dict.
    Returns (total_tokens, num_image_edited).
    """
    if not cost:
        return 0, 0
    tokens, images = 0, 0
    for v in cost.values():
        if isinstance(v, dict):
            tokens += v.get("total_tokens", 0)
            images += v.get("num_image_edited", 0)
    return tokens, images


QWEN_BESTOFN_RESCALED_MODELS = {"qwen3.5-27b-thinking", "qwen3.5-9b-thinking"}


def compute_experiment_cost(
    cases: list[dict], strategy: str, model: str = "", patch_qwen: bool = False
) -> tuple[float, float]:
    """
    Compute per-case total_tokens and num_image_edited, then return the average over cases.
    (Not just the best result — the full cost of running each case.)

    If patch_qwen=True and the model is in QWEN_BESTOFN_RESCALED_MODELS running bestOfN, divide each
    candidate's reported cost by 12.
    """
    apply_patch = patch_qwen and strategy == "bestOfN" and model in QWEN_BESTOFN_RESCALED_MODELS

    per_case_tokens, per_case_images = [], []
    for case in cases:
        tokens, images = 0, 0
        if strategy == "bestOfN":
            for cand in case.get("candidates", []):
                t, i = sum_cost(cand.get("cost"))
                if apply_patch:
                    t //= 12
                    i //= 12
                tokens += t
                images += i
        elif strategy == "self_reflection":
            for attempt in case.get("self_reflection_history", []):
                t, i = sum_cost(attempt.get("cost"))
                tokens += t
                images += i
        elif strategy == "hybrid_reflection":
            for attempt in case.get("hybrid_reflection_history", []):
                t, i = sum_cost(attempt.get("cost"))
                tokens += t
                images += i
        per_case_tokens.append(tokens)
        per_case_images.append(images)
    n = len(per_case_tokens)
    return sum(per_case_tokens) / n, sum(per_case_images) / n


def compute_random_sampling(cases: list[dict], use_rate: bool = False) -> dict | None:
    """
    Compute random_sampling strategy results from bestOfN data.

    For each case i, treat every candidate as one sample.
    Compute avg_total_score[i] and rubric_avg[i] across all candidates.
    Then report the mean of those averages across all cases.
    """
    per_case_rubrics = []
    per_case_totals = []

    for i, case in enumerate(cases):
        candidates = case.get("candidates", [])
        cand_rubrics = []
        cand_totals = []
        for cand in candidates:
            jr = cand.get("judge_results")
            if not isinstance(jr, dict):
                continue
            scores = compute_rubric_scores(jr, use_rate=use_rate)
            cand_rubrics.append(scores["groups"])
            cand_totals.append(scores["total_score"])

        if not cand_totals:
            print(f"  [WARN] random_sampling: no valid candidates for case {i}", file=sys.stderr)
            continue

        # Average across candidates for this case
        avg_total = sum(cand_totals) / len(cand_totals)
        avg_rubrics = {}
        for g in RUBRIC_GROUPS:
            vals = [r.get(g, 0) for r in cand_rubrics]
            avg_rubrics[g] = sum(vals) / len(vals)

        per_case_totals.append(avg_total)
        per_case_rubrics.append(avg_rubrics)

    if not per_case_totals:
        return None

    # Average across cases
    grand_avg_total = sum(per_case_totals) / len(per_case_totals)
    grand_avg_rubrics = {}
    for g in RUBRIC_GROUPS:
        vals = [r.get(g, 0) for r in per_case_rubrics]
        grand_avg_rubrics[g] = sum(vals) / len(vals)

    return {
        "avg_total_score": grand_avg_total,
        "avg_rubrics": grand_avg_rubrics,
        "n_cases": len(per_case_totals),
    }


def analyze_experiment(
    exp_dir: str,
    use_rate: bool = False,
    patch_qwen: bool = False,
    include_random_sampling: bool = False,
) -> list[dict]:
    """
    Analyze one experiment directory.
    Returns a list of result dicts (normally one entry; two if include_random_sampling
    is True and the strategy is bestOfN).
    Returns an empty list if the directory cannot be processed.
    """
    args_path = os.path.join(exp_dir, "args.json")
    if not os.path.exists(args_path):
        return []

    with open(args_path) as f:
        args = json.load(f)

    strategy_raw = args.get("_strategy", "unknown")
    strategy_label = make_strategy_label(args)
    model = args.get("backend_type", "unknown")

    # Find the results JSON
    pattern = os.path.join(exp_dir, "*_results.json")
    result_files = glob.glob(pattern)
    if not result_files:
        print(f"  [WARN] No results file found in {exp_dir}", file=sys.stderr)
        return []

    results_path = result_files[0]
    with open(results_path) as f:
        cases = json.load(f)

    # Compute rubric scores for each case
    per_case_rubrics = []  # list of {group: score} dicts
    per_case_totals = []

    for i, case in enumerate(cases):
        judge_results = get_best_judge_results(case, strategy_raw)
        if judge_results is None:
            print(f"  [WARN] Could not find judge_results for case {i} in {exp_dir}", file=sys.stderr)
            continue
        scores = compute_rubric_scores(judge_results, use_rate=use_rate)
        per_case_rubrics.append(scores["groups"])
        per_case_totals.append(scores["total_score"])

    if not per_case_rubrics:
        return []

    # Average across cases
    avg_rubrics = {}
    for g in RUBRIC_GROUPS:
        vals = [r.get(g, 0) for r in per_case_rubrics]
        avg_rubrics[g] = sum(vals) / len(vals)
    avg_total = sum(per_case_totals) / len(per_case_totals)

    # Total cost across all cases
    total_tokens, total_images = compute_experiment_cost(
        cases, strategy_raw, model=model, patch_qwen=patch_qwen
    )

    results = [{
        "model": model,
        "strategy": strategy_label,
        "avg_total_score": avg_total,
        "avg_rubrics": avg_rubrics,
        "n_cases": len(per_case_rubrics),
        "avg_tokens_per_case": total_tokens,
        "avg_images_edited_per_case": total_images,
    }]

    # random_sampling: only computed for bestOfN experiments when requested
    if include_random_sampling and strategy_raw == "bestOfN":
        rs = compute_random_sampling(cases, use_rate=use_rate)
        if rs is not None:
            num_candidates = args.get("num_candidates", 1)
            results.append({
                "model": model,
                "strategy": "random_sampling",
                "avg_total_score": rs["avg_total_score"],
                "avg_rubrics": rs["avg_rubrics"],
                "n_cases": rs["n_cases"],
                "avg_tokens_per_case": total_tokens / num_candidates,
                "avg_images_edited_per_case": total_images / num_candidates,
            })

    return results


def write_csv(rows: list[dict], output_path: str, sort_key: str):
    """Write rows sorted by sort_key then the other key."""
    other_key = "strategy" if sort_key == "model" else "model"
    rows = sorted(rows, key=lambda r: (r[sort_key], r[other_key]))

    fieldnames = [sort_key, other_key, "avg_total_score"] + [f"rubric_{g}" for g in RUBRIC_GROUPS] + ["avg_tokens_per_case", "avg_images_edited_per_case"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Written: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", help="Directory containing experiment subdirectories")
    parser.add_argument(
        "--rate", action="store_true",
        help="Report rubric scores as pass rate (passes/N per case, then averaged). "
             "Default is raw sum of points.",
    )
    parser.add_argument(
        "--patch-qwen", action="store_true",
        help="Divide the recorded token/image usage of qwen3.5-*-thinking best-of-N runs by 12.",
    )
    parser.add_argument(
        "--random-sampling", action="store_true",
        help="For each bestOfN experiment, also compute a random_sampling strategy result: "
             "average all candidates' scores per case, then report the mean across cases.",
    )
    parser.add_argument(
        "--skip", nargs="+", metavar="KEYWORD", default=[],
        help="Skip experiment subdirectories whose names contain any of these keywords "
             "(e.g. --skip debug tmp old).",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    if not os.path.isdir(results_dir):
        print(f"Error: {results_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    # Find all experiment subdirectories (start with 'results_exp_')
    exp_dirs = sorted(
        d for d in glob.glob(os.path.join(results_dir, "results_exp_*"))
        if os.path.isdir(d)
    )
    if args.skip:
        exp_dirs = [d for d in exp_dirs if not any(kw in os.path.basename(d) for kw in args.skip)]
    print(f"Found {len(exp_dirs)} experiment directories")

    rows = []
    for exp_dir in exp_dirs:
        name = os.path.basename(exp_dir)
        print(f"Processing: {name}")
        results = analyze_experiment(
            exp_dir,
            use_rate=args.rate,
            patch_qwen=args.patch_qwen,
            include_random_sampling=args.random_sampling,
        )
        if not results:
            print(f"  [SKIP] {name}")
            continue

        for result in results:
            row = {
                "model": result["model"],
                "strategy": result["strategy"],
                "avg_total_score": round(result["avg_total_score"], 4),
            }
            for g in RUBRIC_GROUPS:
                row[f"rubric_{g}"] = round(result["avg_rubrics"].get(g, 0), 4)
            row["avg_tokens_per_case"] = round(result["avg_tokens_per_case"], 1)
            row["avg_images_edited_per_case"] = round(result["avg_images_edited_per_case"], 2)
            rows.append(row)
            print(f"  model={result['model']}  strategy={result['strategy']}  "
                  f"avg_total={result['avg_total_score']:.2f}  "
                  f"avg_tokens={result['avg_tokens_per_case']:.0f}  "
                  f"avg_images={result['avg_images_edited_per_case']:.2f}  "
                  f"n_cases={result['n_cases']}")

    if not rows:
        print("No results to write.", file=sys.stderr)
        sys.exit(1)

    # CSV 1: grouped by model
    out1 = os.path.join(results_dir, "best_results_by_model.csv")
    write_csv(rows, out1, sort_key="model")

    # CSV 2: grouped by strategy
    out2 = os.path.join(results_dir, "best_results_by_strategy.csv")
    write_csv(rows, out2, sort_key="strategy")

    print(f"\nDone. {len(rows)} experiments analyzed.")


if __name__ == "__main__":
    main()
