"""
Analyze rubric scores across repeated experiment trials.

Usage:
    python self_reflection/analyze_multirun_rubric_scores.py <results_dir>

Example:
    python self_reflection/analyze_multirun_rubric_scores.py \
        self_reflection/results_repeated   # contains trial_1/, trial_2/, ... with results_exp_* folders

Outputs two CSVs in the results_dir:
    - best_results_by_model.csv
    - best_results_by_strategy.csv
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

RUBRIC_GROUPS = [str(i) for i in range(1, 10)]
BASE_METRIC_NAMES = ["avg_total_score", "avg_tokens_per_case", "avg_images_edited_per_case"]


def make_strategy_label(args: dict) -> str:
    strategy = args.get("_strategy", "unknown")
    if strategy == "bestOfN":
        n = args.get("num_candidates", "?")
        return f"bestOfN_N{n}"
    if strategy == "self_reflection":
        n = args.get("max_attempts", "?")
        return f"self_reflection_N{n}"
    if strategy == "hybrid_reflection":
        nc = args.get("num_candidates", "?")
        na = args.get("max_attempts", "?")
        label = f"hybrid_reflection_{nc}x{na}"
        if args.get("max_edit_image_attempts_before_failure", 3) == 0:
            label += "_noreset"
        return label
    return strategy


def get_best_judge_results(case: dict, strategy: str) -> dict | None:
    if strategy == "bestOfN":
        for cand in case.get("candidates", []):
            if cand.get("rank") == 1:
                return cand.get("judge_results")
        return None

    if strategy == "self_reflection":
        best_attempt = case.get("best_attempt")
        if best_attempt is None:
            return None
        for attempt in case.get("self_reflection_history", []):
            if attempt.get("attempt") == best_attempt:
                return attempt.get("judge_results")
        return None

    if strategy == "hybrid_reflection":
        best_attempt = case.get("best_attempt")
        if best_attempt is None:
            return None
        for attempt in case.get("hybrid_reflection_history", []):
            if attempt.get("attempt") == best_attempt:
                return attempt.get("judge_results")
        return None

    return None


def sort_rubric_key(key: str) -> tuple:
    parts = []
    for piece in key.split("."):
        try:
            parts.append((0, int(piece)))
        except ValueError:
            parts.append((1, piece))
    return tuple(parts)


def make_rubric_metric_name(rubric_key: str) -> str:
    return f"rubric_{rubric_key}"


def compute_rubric_scores(
    judge_results: dict,
    use_rate: bool = False,
    group_by_parent: bool = True,
) -> dict:
    group_pass = defaultdict(int)
    group_total = defaultdict(int)
    for ev in judge_results.get("criteria_evaluation", []):
        criteria = ev.get("criteria", "")
        rubric_key = criteria.split(".")[0] if group_by_parent else criteria
        group_total[rubric_key] += 1
        group_pass[rubric_key] += ev.get("points", 0)
    if use_rate:
        group_scores = {g: group_pass[g] / group_total[g] for g in group_total}
    else:
        group_scores = {g: group_pass[g] for g in group_total}
    total_score = judge_results.get("total_score", sum(group_pass.values()))
    return {"groups": group_scores, "total_score": total_score}


def sum_cost(cost: dict | None) -> tuple[int, int]:
    if not cost:
        return 0, 0
    tokens, images = 0, 0
    for value in cost.values():
        if isinstance(value, dict):
            tokens += value.get("total_tokens", 0)
            images += value.get("num_image_edited", 0)
    return tokens, images


QWEN_BESTOFN_RESCALED_MODELS = {"qwen3.5-27b-thinking", "qwen3.5-9b-thinking"}


def compute_experiment_cost(
    cases: list[dict], strategy: str, model: str = "", patch_qwen: bool = False
) -> tuple[float, float]:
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


def average_metric_dicts(metric_dicts: list[dict], rubric_keys: list[str]) -> dict:
    avg_metrics = {}
    for rubric_key in rubric_keys:
        vals = [metric_dict.get(rubric_key, 0) for metric_dict in metric_dicts]
        avg_metrics[rubric_key] = sum(vals) / len(vals)
    return avg_metrics


def compute_random_sampling_cases(
    cases: list[dict],
    use_rate: bool = False,
    group_by_parent: bool = True,
) -> dict | None:
    per_case_rubrics = []
    per_case_totals = []
    observed_rubric_keys = set()

    for i, case in enumerate(cases):
        cand_rubrics = []
        cand_totals = []
        for cand in case.get("candidates", []):
            judge_results = cand.get("judge_results")
            if not isinstance(judge_results, dict):
                continue
            scores = compute_rubric_scores(
                judge_results,
                use_rate=use_rate,
                group_by_parent=group_by_parent,
            )
            cand_rubrics.append(scores["groups"])
            cand_totals.append(scores["total_score"])
            observed_rubric_keys.update(scores["groups"])

        if not cand_totals:
            print(f"  [WARN] random_sampling: no valid candidates for case {i}", file=sys.stderr)
            continue

        per_case_totals.append(sum(cand_totals) / len(cand_totals))
        per_case_rubrics.append(cand_rubrics)

    if not per_case_totals:
        return None

    rubric_keys = sorted(observed_rubric_keys, key=sort_rubric_key)
    averaged_per_case_rubrics = [
        average_metric_dicts(cand_rubrics, rubric_keys) for cand_rubrics in per_case_rubrics
    ]

    return {
        "per_case_totals": per_case_totals,
        "per_case_rubrics": averaged_per_case_rubrics,
        "rubric_keys": rubric_keys,
        "n_cases": len(per_case_totals),
    }


def make_candidate_strategy_label(candidate_index: int) -> str:
    if candidate_index > 0:
        return f"candidate_{candidate_index}"
    if candidate_index == 0:
        return "random_candidate"
    return f"random_candidate_seed_{abs(candidate_index)}"


def compute_selected_candidate_cases(
    cases: list[dict],
    candidate_index: int,
    use_rate: bool = False,
    group_by_parent: bool = True,
) -> dict | None:
    per_case_rubrics = []
    per_case_totals = []
    observed_rubric_keys = set()
    if candidate_index < 0:
        rng = random.Random(abs(candidate_index))
    elif candidate_index == 0:
        # A fresh RNG with no explicit seed uses Python's default random seeding,
        # which draws a different seed for each run.
        rng = random.Random()
    else:
        rng = None

    for i, case in enumerate(cases):
        candidates = case.get("candidates", [])
        if not candidates:
            print(f"  [WARN] candidate selection: no candidates for case {i}", file=sys.stderr)
            continue

        if candidate_index > 0:
            if candidate_index > len(candidates):
                raise ValueError(
                    f"candidate index {candidate_index} is out of range for case {i} "
                    f"(only {len(candidates)} candidates)"
                )
            selected_candidate = candidates[candidate_index - 1]
        else:
            assert rng is not None
            selected_candidate = rng.choice(candidates)

        judge_results = selected_candidate.get("judge_results")
        if not isinstance(judge_results, dict):
            print(f"  [WARN] candidate selection: invalid judge_results for case {i}", file=sys.stderr)
            continue

        scores = compute_rubric_scores(
            judge_results,
            use_rate=use_rate,
            group_by_parent=group_by_parent,
        )
        per_case_rubrics.append(scores["groups"])
        per_case_totals.append(scores["total_score"])
        observed_rubric_keys.update(scores["groups"])

    if not per_case_totals:
        return None

    rubric_keys = sorted(observed_rubric_keys, key=sort_rubric_key)
    return {
        "per_case_totals": per_case_totals,
        "per_case_rubrics": per_case_rubrics,
        "rubric_keys": rubric_keys,
        "n_cases": len(per_case_totals),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def average_rubrics(per_case_rubrics: list[dict], rubric_keys: list[str]) -> dict:
    return average_metric_dicts(per_case_rubrics, rubric_keys)


def load_experiment_cases(exp_dir: str) -> tuple[dict, list[dict]] | tuple[None, None]:
    args_path = os.path.join(exp_dir, "args.json")
    if not os.path.exists(args_path):
        return None, None

    with open(args_path) as handle:
        args = json.load(handle)

    result_files = glob.glob(os.path.join(exp_dir, "*_results.json"))
    if not result_files:
        print(f"  [WARN] No results file found in {exp_dir}", file=sys.stderr)
        return None, None

    with open(result_files[0]) as handle:
        cases = json.load(handle)

    return args, cases


def analyze_single_experiment(
    exp_dir: str,
    use_rate: bool = False,
    patch_qwen: bool = False,
    include_random_sampling: bool = False,
    candidate_index: int | None = None,
    report_subcriteria: bool = False,
) -> list[dict]:
    args, cases = load_experiment_cases(exp_dir)
    if args is None:
        return []

    strategy_raw = args.get("_strategy", "unknown")
    strategy_label = make_strategy_label(args)
    model = args.get("backend_type", "unknown")
    group_by_parent = not report_subcriteria

    per_case_rubrics = []
    per_case_totals = []
    observed_rubric_keys = set()
    for i, case in enumerate(cases):
        judge_results = get_best_judge_results(case, strategy_raw)
        if judge_results is None:
            print(f"  [WARN] Could not find judge_results for case {i} in {exp_dir}", file=sys.stderr)
            continue
        scores = compute_rubric_scores(
            judge_results,
            use_rate=use_rate,
            group_by_parent=group_by_parent,
        )
        per_case_rubrics.append(scores["groups"])
        per_case_totals.append(scores["total_score"])
        observed_rubric_keys.update(scores["groups"])

    if not per_case_totals:
        return []

    rubric_keys = (
        RUBRIC_GROUPS if group_by_parent else sorted(observed_rubric_keys, key=sort_rubric_key)
    )
    avg_tokens, avg_images = compute_experiment_cost(
        cases, strategy_raw, model=model, patch_qwen=patch_qwen
    )
    results = [{
        "model": model,
        "strategy": strategy_label,
        "per_case_totals": per_case_totals,
        "per_case_rubrics": per_case_rubrics,
        "rubric_keys": rubric_keys,
        "avg_tokens_per_case": avg_tokens,
        "avg_images_edited_per_case": avg_images,
        "n_cases": len(per_case_totals),
    }]

    if include_random_sampling and strategy_raw == "bestOfN":
        random_sampling = compute_random_sampling_cases(
            cases,
            use_rate=use_rate,
            group_by_parent=group_by_parent,
        )
        if random_sampling is not None:
            num_candidates = args.get("num_candidates", 1)
            results.append({
                "model": model,
                "strategy": "random_sampling",
                "per_case_totals": random_sampling["per_case_totals"],
                "per_case_rubrics": random_sampling["per_case_rubrics"],
                "rubric_keys": random_sampling["rubric_keys"],
                "avg_tokens_per_case": avg_tokens / num_candidates,
                "avg_images_edited_per_case": avg_images / num_candidates,
                "n_cases": random_sampling["n_cases"],
            })

    if candidate_index is not None and strategy_raw == "bestOfN":
        selected_candidate = compute_selected_candidate_cases(
            cases,
            candidate_index=candidate_index,
            use_rate=use_rate,
            group_by_parent=group_by_parent,
        )
        if selected_candidate is not None:
            results.append({
                "model": model,
                "strategy": make_candidate_strategy_label(candidate_index),
                "per_case_totals": selected_candidate["per_case_totals"],
                "per_case_rubrics": selected_candidate["per_case_rubrics"],
                "rubric_keys": selected_candidate["rubric_keys"],
                "avg_tokens_per_case": avg_tokens,
                "avg_images_edited_per_case": avg_images,
                "n_cases": selected_candidate["n_cases"],
            })

    return results


def experiment_to_trial_metrics(result: dict, rubric_metric_names: list[str]) -> dict:
    metrics = {"avg_total_score": mean(result["per_case_totals"])}
    avg_rubrics = average_rubrics(result["per_case_rubrics"], result["rubric_keys"])
    for metric_name in rubric_metric_names:
        rubric_key = metric_name.removeprefix("rubric_")
        metrics[metric_name] = avg_rubrics.get(rubric_key, 0)
    metrics["avg_tokens_per_case"] = result["avg_tokens_per_case"]
    metrics["avg_images_edited_per_case"] = result["avg_images_edited_per_case"]
    return metrics


def aggregate_trial_level(
    group_key: tuple[str, str],
    entries: list[dict],
    aggregation_level: str,
    rubric_metric_names: list[str],
) -> dict:
    metric_names = ["avg_total_score"] + rubric_metric_names + [
        "avg_tokens_per_case",
        "avg_images_edited_per_case",
    ]
    metrics_by_name = {metric: [] for metric in metric_names}
    total_cases = 0
    for entry in entries:
        trial_metrics = experiment_to_trial_metrics(entry, rubric_metric_names)
        for metric in metric_names:
            metrics_by_name[metric].append(trial_metrics[metric])
        total_cases += entry["n_cases"]

    row = {
        "model": group_key[0],
        "strategy": group_key[1],
        "aggregation_level": aggregation_level,
        "n_trials": len(entries),
        "n_cases": total_cases,
    }
    for metric in metric_names:
        row[f"{metric}_mean"] = mean(metrics_by_name[metric])
        row[f"{metric}_std"] = sample_std(metrics_by_name[metric])
    return row


def aggregate_case_level(
    group_key: tuple[str, str],
    entries: list[dict],
    aggregation_level: str,
    rubric_metric_names: list[str],
    report_rubric_totals: bool = False,
) -> dict:
    per_case_totals = []
    per_case_rubrics = []
    token_values = []
    image_values = []

    for entry in entries:
        per_case_totals.extend(entry["per_case_totals"])
        per_case_rubrics.extend(entry["per_case_rubrics"])
        token_values.extend([entry["avg_tokens_per_case"]] * entry["n_cases"])
        image_values.extend([entry["avg_images_edited_per_case"]] * entry["n_cases"])

    row = {
        "model": group_key[0],
        "strategy": group_key[1],
        "aggregation_level": aggregation_level,
        "n_trials": len(entries),
        "n_cases": len(per_case_totals),
        "avg_total_score_mean": mean(per_case_totals),
        "avg_total_score_std": sample_std(per_case_totals),
        "avg_tokens_per_case_mean": mean(token_values),
        "avg_tokens_per_case_std": sample_std(token_values),
        "avg_images_edited_per_case_mean": mean(image_values),
        "avg_images_edited_per_case_std": sample_std(image_values),
    }

    for metric_name in rubric_metric_names:
        rubric_key = metric_name.removeprefix("rubric_")
        values = [rubrics.get(rubric_key, 0) for rubrics in per_case_rubrics]
        row[f"{metric_name}_mean"] = mean(values)
        row[f"{metric_name}_std"] = sample_std(values)
        if report_rubric_totals:
            row[f"{metric_name}_total"] = sum(values)
    return row


def collect_rubric_metric_names(grouped_entries: dict) -> list[str]:
    rubric_keys = set()
    for entries in grouped_entries.values():
        for entry in entries:
            rubric_keys.update(entry["rubric_keys"])
    return [make_rubric_metric_name(key) for key in sorted(rubric_keys, key=sort_rubric_key)]


def aggregate_entries(
    grouped_entries: dict,
    aggregation_level: str,
    rubric_metric_names: list[str],
    report_rubric_totals: bool = False,
) -> list[dict]:
    rows = []
    for group_key, entries in sorted(grouped_entries.items()):
        if aggregation_level == "trial":
            rows.append(
                aggregate_trial_level(group_key, entries, aggregation_level, rubric_metric_names)
            )
        else:
            rows.append(
                aggregate_case_level(
                    group_key,
                    entries,
                    aggregation_level,
                    rubric_metric_names,
                    report_rubric_totals=report_rubric_totals,
                )
            )
    return rows


def round_row(
    row: dict,
    rubric_metric_names: list[str],
    report_rubric_totals: bool = False,
) -> dict:
    rounded = {
        "model": row["model"],
        "strategy": row["strategy"],
        "aggregation_level": row["aggregation_level"],
        "n_trials": row["n_trials"],
        "n_cases": row["n_cases"],
    }
    for metric in ["avg_total_score"] + rubric_metric_names:
        rounded[f"{metric}_mean"] = round(row[f"{metric}_mean"], 4)
        rounded[f"{metric}_std"] = round(row[f"{metric}_std"], 4)
        if report_rubric_totals and metric != "avg_total_score":
            rounded[f"{metric}_total"] = round(row[f"{metric}_total"], 4)
    rounded["avg_tokens_per_case_mean"] = round(row["avg_tokens_per_case_mean"], 1)
    rounded["avg_tokens_per_case_std"] = round(row["avg_tokens_per_case_std"], 1)
    rounded["avg_images_edited_per_case_mean"] = round(row["avg_images_edited_per_case_mean"], 2)
    rounded["avg_images_edited_per_case_std"] = round(row["avg_images_edited_per_case_std"], 2)
    return rounded


def write_csv(
    rows: list[dict],
    output_path: str,
    sort_key: str,
    rubric_metric_names: list[str],
    report_rubric_totals: bool = False,
) -> None:
    other_key = "strategy" if sort_key == "model" else "model"
    rows = sorted(rows, key=lambda row: (row[sort_key], row[other_key]))
    fieldnames = (
        [sort_key, other_key, "aggregation_level", "n_trials", "n_cases"]
        + [f"avg_total_score_{suffix}" for suffix in ("mean", "std")]
        + [f"{metric_name}_{suffix}" for metric_name in rubric_metric_names for suffix in ("mean", "std")]
        + ([f"{metric_name}_total" for metric_name in rubric_metric_names] if report_rubric_totals else [])
        + [f"avg_tokens_per_case_{suffix}" for suffix in ("mean", "std")]
        + [f"avg_images_edited_per_case_{suffix}" for suffix in ("mean", "std")]
    )
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Written: {output_path}")


def build_output_suffix(args: argparse.Namespace) -> str:
    parts = [args.aggregation_level]
    if args.random_sampling:
        parts.append("random_sampling")
    if args.candidate_index is not None:
        parts.append(make_candidate_strategy_label(args.candidate_index))
    if args.subcriteria:
        parts.append("subcriteria")
    if args.rate:
        parts.append("rate")
    if args.patch_qwen:
        parts.append("patch_qwen")
    if args.report_rubric_totals:
        parts.append("rubric_totals")
    return "_".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", help="Directory containing trial subdirectories")
    parser.add_argument(
        "--aggregation-level",
        choices=("trial", "case"),
        default="trial",
        help="Aggregate repeated runs across trials or across pooled cases. Default: trial.",
    )
    parser.add_argument(
        "--rate",
        action="store_true",
        help="Report rubric scores as pass rate (passes/N per case, then averaged). Default is raw sum of points.",
    )
    parser.add_argument(
        "--patch-qwen",
        action="store_true",
        help="Divide the recorded token/image usage of qwen3.5-*-thinking best-of-N runs by 12.",
    )
    parser.add_argument(
        "--random-sampling",
        action="store_true",
        help="For each bestOfN experiment, also compute a random_sampling strategy result.",
    )
    parser.add_argument(
        "--candidate-index",
        type=int,
        help="For each bestOfN experiment, also compute a candidate-selection strategy. "
             "Positive N uses the Nth candidate (1-based, so 1 is the original first-candidate behavior). "
             "0 samples a random candidate per case using a fresh random seed each run. "
             "Negative N samples a random candidate per case with seed abs(N).",
    )
    parser.add_argument(
        "--subcriteria",
        action="store_true",
        help="Report individual rubric subcriteria such as 1.1, 1.2, ... instead of grouping by 1, 2, ...",
    )
    parser.add_argument(
        "--report-rubric-totals",
        action="store_true",
        help="Also report raw pooled totals for each rubric. Only supported with --aggregation-level case.",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        metavar="KEYWORD",
        default=[],
        help="Skip experiment subdirectories whose names contain any of these keywords.",
    )
    args = parser.parse_args()

    if args.report_rubric_totals and args.aggregation_level != "case":
        print(
            "Error: --report-rubric-totals only supports --aggregation-level case",
            file=sys.stderr,
        )
        sys.exit(1)

    if not os.path.isdir(args.results_dir):
        print(f"Error: {args.results_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    trial_dirs = sorted(
        trial_dir
        for trial_dir in glob.glob(os.path.join(args.results_dir, "trial_*"))
        if os.path.isdir(trial_dir)
    )
    if not trial_dirs:
        print(f"Error: no trial_* directories found in {args.results_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(trial_dirs)} trial directories")
    grouped_entries = defaultdict(list)
    for trial_dir in trial_dirs:
        trial_name = os.path.basename(trial_dir)
        exp_dirs = sorted(
            exp_dir
            for exp_dir in glob.glob(os.path.join(trial_dir, "results_exp_*"))
            if os.path.isdir(exp_dir)
        )
        if args.skip:
            exp_dirs = [
                exp_dir
                for exp_dir in exp_dirs
                if not any(keyword in os.path.basename(exp_dir) for keyword in args.skip)
            ]
        print(f"Processing {trial_name}: {len(exp_dirs)} experiment directories")
        for exp_dir in exp_dirs:
            name = os.path.basename(exp_dir)
            results = analyze_single_experiment(
                exp_dir,
                use_rate=args.rate,
                patch_qwen=args.patch_qwen,
                include_random_sampling=args.random_sampling,
                candidate_index=args.candidate_index,
                report_subcriteria=args.subcriteria,
            )
            if not results:
                print(f"  [SKIP] {name}")
                continue
            for result in results:
                grouped_entries[(result["model"], result["strategy"])].append(result)

    if not grouped_entries:
        print("No results to write.", file=sys.stderr)
        sys.exit(1)

    rubric_metric_names = collect_rubric_metric_names(grouped_entries)
    rows = [
        round_row(
            row,
            rubric_metric_names,
            report_rubric_totals=args.report_rubric_totals,
        )
        for row in aggregate_entries(
            grouped_entries,
            args.aggregation_level,
            rubric_metric_names,
            report_rubric_totals=args.report_rubric_totals,
        )
    ]

    output_suffix = build_output_suffix(args)

    out1 = os.path.join(args.results_dir, f"best_results_by_model_{output_suffix}.csv")
    write_csv(
        rows,
        out1,
        sort_key="model",
        rubric_metric_names=rubric_metric_names,
        report_rubric_totals=args.report_rubric_totals,
    )

    out2 = os.path.join(args.results_dir, f"best_results_by_strategy_{output_suffix}.csv")
    write_csv(
        rows,
        out2,
        sort_key="strategy",
        rubric_metric_names=rubric_metric_names,
        report_rubric_totals=args.report_rubric_totals,
    )

    print(f"\nDone. {len(rows)} aggregated rows written.")


if __name__ == "__main__":
    main()
