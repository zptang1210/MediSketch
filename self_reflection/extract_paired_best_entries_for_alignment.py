#!/usr/bin/env python3
"""
Extract paired best entries for alignment analysis between two judges.

Reads a merged config containing two judges' experiment directories and:
  1. Extracts best entries per judge per critic
  2. Determines the winner (higher judge total_score) per judge
  3. Computes criterion-level alignment metrics between the two judges

Usage:
    python self_reflection/extract_paired_best_entries_for_alignment.py \
        --pairs_config self_reflection/alignment/data_pairs.json \
        --output_path self_reflection/alignment/paired_best_entries.json \
        --base_dir /path/to/MediSketch
"""

import argparse
import glob
import json
import math
import os
from collections import Counter


# ---------------------------------------------------------------------------
# Experiment-type helpers (from extract_paired_best_entries.py)
# ---------------------------------------------------------------------------

def detect_exp_type(dir_path: str) -> str:
    dirname = os.path.basename(os.path.normpath(dir_path))
    if "bestOfN" in dirname:
        return "bestOfN"
    elif "hybrid_reflection" in dirname:
        return "hybrid_reflection"
    elif "self_reflection" in dirname:
        return "self_reflection"
    raise ValueError(f"Cannot determine experiment type from directory: {dirname!r}")


def get_case_files(dir_path: str, exp_type: str) -> list:
    patterns = {
        "bestOfN": "candidates_bestOfN_*.json",
        "hybrid_reflection": "hybrid_reflection_process_*.json",
        "self_reflection": "self_reflection_process_*.json",
    }
    pattern = os.path.join(dir_path, patterns[exp_type])
    files = sorted(glob.glob(pattern))
    if not files:
        raise ValueError(f"No case files matching {pattern!r}")
    return files


def extract_best_entry(file_path: str, exp_type: str) -> tuple:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if exp_type == "bestOfN":
        candidates = data.get("candidates", [])
        best = next((c for c in candidates if c.get("rank") == 1), None)
        if best is None:
            raise ValueError(f"{file_path}: no candidate with rank=1")
        return best, best["judge_results"]["total_score"]

    history_key = (
        "hybrid_reflection_history" if exp_type == "hybrid_reflection"
        else "self_reflection_history"
    )
    best_idx = data.get("best_attempt")
    if best_idx is None:
        raise ValueError(f"{file_path}: missing 'best_attempt'")
    history = data.get(history_key)
    if not isinstance(history, list) or not history:
        raise ValueError(f"{file_path}: missing or empty '{history_key}'")
    if best_idx >= len(history):
        raise ValueError(
            f"{file_path}: best_attempt={best_idx} out of range (len={len(history)})"
        )
    entry = history[best_idx]
    return entry, entry["judge_results"]["total_score"]


# ---------------------------------------------------------------------------
# Statistical helpers (from analyze_judge_alignment.py)
# ---------------------------------------------------------------------------

def safe_mean(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def average_ranks(values):
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def pearson_correlation(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length.")
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def spearman_correlation(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length.")
    if len(xs) < 2:
        return None
    return pearson_correlation(average_ranks(xs), average_ranks(ys))


def mean_absolute_difference(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length.")
    if not xs:
        return None
    return sum(abs(x - y) for x, y in zip(xs, ys)) / len(xs)


def binary_confusion(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length.")
    counts = Counter()
    for x, y in zip(xs, ys):
        if x not in (0, 1) or y not in (0, 1):
            raise ValueError(f"Expected binary labels 0/1, got ({x}, {y}).")
        counts[(x, y)] += 1
    return {
        "00": counts[(0, 0)],
        "01": counts[(0, 1)],
        "10": counts[(1, 0)],
        "11": counts[(1, 1)],
    }


def observed_agreement(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length.")
    if not xs:
        return None
    return sum(int(x == y) for x, y in zip(xs, ys)) / len(xs)


def cohen_kappa(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length.")
    n = len(xs)
    if n == 0:
        return None
    po = observed_agreement(xs, ys)
    cx = Counter(xs)
    cy = Counter(ys)
    pe = sum((cx[label] / n) * (cy[label] / n) for label in set(cx) | set(cy))
    if math.isclose(1.0 - pe, 0.0):
        return 1.0 if math.isclose(po, 1.0) else None
    return (po - pe) / (1.0 - pe)


def positive_agreement(xs, ys):
    cm = binary_confusion(xs, ys)
    denom = 2 * cm["11"] + cm["01"] + cm["10"]
    if denom == 0:
        return None
    return 2 * cm["11"] / denom


def negative_agreement(xs, ys):
    cm = binary_confusion(xs, ys)
    denom = 2 * cm["00"] + cm["01"] + cm["10"]
    if denom == 0:
        return None
    return 2 * cm["00"] / denom


def quadratic_weighted_kappa(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length.")
    if not xs:
        return None
    labels = sorted(set(xs) | set(ys))
    if len(labels) == 1:
        return 1.0
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    observed_mat = [[0.0] * k for _ in range(k)]
    for x, y in zip(xs, ys):
        observed_mat[index[x]][index[y]] += 1.0
    n = float(len(xs))
    hist_x = [0.0] * k
    hist_y = [0.0] * k
    for x in xs:
        hist_x[index[x]] += 1.0
    for y in ys:
        hist_y[index[y]] += 1.0
    expected = [[(hist_x[i] * hist_y[j]) / n for j in range(k)] for i in range(k)]
    numerator = 0.0
    denominator = 0.0
    for i in range(k):
        for j in range(k):
            weight = ((i - j) ** 2) / ((k - 1) ** 2)
            numerator += weight * observed_mat[i][j]
            denominator += weight * expected[i][j]
    if math.isclose(denominator, 0.0):
        return 1.0 if math.isclose(numerator, 0.0) else None
    return 1.0 - (numerator / denominator)


def normalize_criteria(criteria_evaluation, record_fpath):
    """Convert criteria_evaluation list into {criterion_id: {points}} map."""
    if not isinstance(criteria_evaluation, list):
        raise ValueError(f"{record_fpath}: criteria_evaluation must be a list.")
    normalized = {}
    for item in criteria_evaluation:
        criterion_id = item.get("criteria")
        if not criterion_id:
            raise ValueError(f"{record_fpath}: missing criteria id.")
        if criterion_id in normalized:
            raise ValueError(f"{record_fpath}: duplicate criterion id {criterion_id!r}.")
        points = item.get("points")
        if points not in (0, 1):
            raise ValueError(
                f"{record_fpath}: criterion {criterion_id!r} has non-binary points {points!r}."
            )
        normalized[criterion_id] = {"points": points}
    return normalized


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

def extract_pairs_for_alignment(pairs_config: dict, base_dir: str | None = None,
                                do_alignment: bool = True) -> list:
    """
    Build per-case result dicts from the alignment pairs config.

    Each element::

        {
            "pair_idx": int,
            "case": int,
            "judge_results": {
                "<judge>": {
                    "raw_data": {
                        "<critic>": {"entry": ..., "record_fpath": ...},
                        ...
                    },
                    "winner": "<critic>" | "tie"
                },
                ...
            },
            "winner_aligned": bool   # only present when do_alignment=True
        }
    """
    critics = pairs_config["all_critics"]
    judges = pairs_config["all_judges"]
    pairs = pairs_config["pairs"]
    results = []

    for pair_idx, pair in enumerate(pairs):
        first_judge = judges[0]
        first_dir = pair[first_judge][critics[0]]
        if base_dir:
            first_dir = os.path.join(base_dir, first_dir)
        first_exp_type = detect_exp_type(first_dir)
        n_cases = len(get_case_files(first_dir, first_exp_type))

        for case_local_idx in range(n_cases):
            case_num = case_local_idx + 1
            judge_results = {}

            for judge in judges:
                raw_data = {}
                scores = {}

                for critic in critics:
                    dir_path = pair[judge][critic]
                    resolved = os.path.join(base_dir, dir_path) if base_dir else dir_path
                    exp_type = detect_exp_type(resolved)
                    case_files = get_case_files(resolved, exp_type)

                    if case_local_idx >= len(case_files):
                        raise ValueError(
                            f"pair {pair_idx}, case {case_num}, judge {judge!r}: "
                            f"critic {critic!r} only has {len(case_files)} case file(s)"
                        )

                    fpath = case_files[case_local_idx]
                    entry, total_score = extract_best_entry(fpath, exp_type)

                    record_fpath = (
                        os.path.relpath(fpath, base_dir) if base_dir else os.path.abspath(fpath)
                    )
                    raw_data[critic] = {"entry": entry, "record_fpath": record_fpath}
                    scores[critic] = total_score

                max_score = max(scores.values())
                winners = [c for c, s in scores.items() if s == max_score]
                winner = winners[0] if len(winners) == 1 else "tie"

                judge_results[judge] = {"raw_data": raw_data, "winner": winner}

            record = {
                "pair_idx": pair_idx,
                "case": case_num,
                "judge_results": judge_results,
            }
            if do_alignment:
                all_winners = [judge_results[j]["winner"] for j in judges]
                # A tie counts as matching any winner
                record["winner_aligned"] = "tie" in all_winners or len(set(all_winners)) == 1

            results.append(record)

    return results


# ---------------------------------------------------------------------------
# Alignment summary computation
# ---------------------------------------------------------------------------

def compute_winner_distribution(results: list, judges: list) -> dict:
    """Count winner distribution per judge."""
    return {
        judge: dict(Counter(r["judge_results"][judge]["winner"] for r in results))
        for judge in judges
    }


def compute_alignment_summary(results: list, judges: list, critics: list) -> dict:
    """Compute alignment metrics between judges[0] and judges[1]."""
    judge_a, judge_b = judges[0], judges[1]

    raw_winners_a = [r["judge_results"][judge_a]["winner"] for r in results]
    raw_winners_b = [r["judge_results"][judge_b]["winner"] for r in results]
    # Treat tie as matching the other judge's winner
    winners_a = [wb if wa == "tie" else wa for wa, wb in zip(raw_winners_a, raw_winners_b)]
    winners_b = [wa if wb == "tie" else wb for wa, wb in zip(raw_winners_a, raw_winners_b)]

    all_points_a = []
    all_points_b = []
    total_scores_a = []
    total_scores_b = []

    for result in results:
        for critic in critics:
            entry_a = result["judge_results"][judge_a]["raw_data"][critic]["entry"]
            entry_b = result["judge_results"][judge_b]["raw_data"][critic]["entry"]
            fpath_a = result["judge_results"][judge_a]["raw_data"][critic]["record_fpath"]
            fpath_b = result["judge_results"][judge_b]["raw_data"][critic]["record_fpath"]

            criteria_map_a = normalize_criteria(
                entry_a["judge_results"]["criteria_evaluation"], fpath_a
            )
            criteria_map_b = normalize_criteria(
                entry_b["judge_results"]["criteria_evaluation"], fpath_b
            )

            for cid in sorted(criteria_map_a.keys()):
                all_points_a.append(criteria_map_a[cid]["points"])
                all_points_b.append(criteria_map_b[cid]["points"])

            total_scores_a.append(entry_a["judge_results"]["total_score"])
            total_scores_b.append(entry_b["judge_results"]["total_score"])

    cm = binary_confusion(all_points_a, all_points_b)
    criterion_level_micro = {
        "n": len(all_points_a),
        "observed_agreement": observed_agreement(all_points_a, all_points_b),
        "cohen_kappa": cohen_kappa(all_points_a, all_points_b),
        "positive_agreement": positive_agreement(all_points_a, all_points_b),
        "negative_agreement": negative_agreement(all_points_a, all_points_b),
        f"pass_rate_{judge_a}": sum(all_points_a) / len(all_points_a) if all_points_a else None,
        f"pass_rate_{judge_b}": sum(all_points_b) / len(all_points_b) if all_points_b else None,
        "confusion_matrix": cm,
    }

    total_score_metrics = {
        "n_cases": len(total_scores_a),
        "exact_match_rate": observed_agreement(total_scores_a, total_scores_b),
        "mean_absolute_difference": mean_absolute_difference(total_scores_a, total_scores_b),
        "pearson_correlation": pearson_correlation(total_scores_a, total_scores_b),
        "spearman_correlation": spearman_correlation(total_scores_a, total_scores_b),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(total_scores_a, total_scores_b),
    }

    return {
        "judge_a": judge_a,
        "judge_b": judge_b,
        "winner_agreement_rate": observed_agreement(winners_a, winners_b),
        "winner_cohen_kappa": cohen_kappa(winners_a, winners_b),
        "criterion_level_micro": criterion_level_micro,
        "total_score": total_score_metrics,
    }


# ---------------------------------------------------------------------------
# Alignment report Markdown builder
# ---------------------------------------------------------------------------

def _fmt(value, fmt=".4f") -> str:
    if value is None:
        return "N/A"
    return format(value, fmt)


def build_alignment_report_md(
    alignment_summary: dict,
    winner_distribution: dict,
    results: list,
    source_config_name: str,
) -> str:
    a = alignment_summary
    judge_a = a["judge_a"]
    judge_b = a["judge_b"]
    n_cases = len(results)
    winner_align_count = sum(1 for r in results if r.get("winner_aligned", False))

    lines = []

    lines.append(f"# Judge Alignment Report: `{judge_a}` vs `{judge_b}`\n")
    lines.append(f"Source: `{source_config_name}`  \n")
    lines.append(f"Total cases: **{n_cases}**\n\n")

    # ── Winner-level agreement ───────────────────────────────────────────────
    lines.append("## Winner-Level Agreement\n\n")

    lines.append(
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| Agreement rate | {_fmt(a['winner_agreement_rate'])} |\n"
        f"| Cohen's kappa  | {_fmt(a['winner_cohen_kappa'])} |\n"
        f"| Cases aligned  | {winner_align_count} / {n_cases} |\n\n"
    )

    # Winner distribution per judge
    lines.append("### Winner Distribution\n\n")
    all_winner_keys = sorted(
        set(k for d in winner_distribution.values() for k in d)
    )
    header_cols = " | ".join(all_winner_keys)
    sep_cols = " | ".join(["---"] * len(all_winner_keys))
    lines.append(f"| Judge | {header_cols} |\n")
    lines.append(f"|-------|{sep_cols}|\n")
    for judge, dist in winner_distribution.items():
        counts = " | ".join(str(dist.get(k, 0)) for k in all_winner_keys)
        lines.append(f"| `{judge}` | {counts} |\n")
    lines.append("\n")

    # Per-case winner comparison table
    lines.append("### Per-Case Winner Comparison\n\n")
    lines.append(f"| Case | Pair | `{judge_a}` winner | `{judge_b}` winner | Aligned |\n")
    lines.append("|------|------|--------------------|--------------------|---------|\n")
    for r in results:
        wa = r["judge_results"][judge_a]["winner"]
        wb = r["judge_results"][judge_b]["winner"]
        aligned = r.get("winner_aligned", "—")
        aligned_str = "yes" if aligned is True else ("no" if aligned is False else str(aligned))
        lines.append(
            f"| {r['case']} | {r['pair_idx']} | `{wa}` | `{wb}` | {aligned_str} |\n"
        )
    lines.append("\n")

    # ── Criterion-level metrics ──────────────────────────────────────────────
    clm = a["criterion_level_micro"]
    lines.append("## Criterion-Level Metrics (Micro)\n\n")
    lines.append(
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| N (criterion evaluations) | {clm['n']} |\n"
        f"| Observed agreement | {_fmt(clm['observed_agreement'])} |\n"
        f"| Cohen's kappa | {_fmt(clm['cohen_kappa'])} |\n"
        f"| Positive agreement | {_fmt(clm['positive_agreement'])} |\n"
        f"| Negative agreement | {_fmt(clm['negative_agreement'])} |\n"
        f"| Pass rate `{judge_a}` | {_fmt(clm.get(f'pass_rate_{judge_a}'))} |\n"
        f"| Pass rate `{judge_b}` | {_fmt(clm.get(f'pass_rate_{judge_b}'))} |\n\n"
    )

    cm = clm["confusion_matrix"]
    lines.append("### Confusion Matrix (criterion pass/fail)\n\n")
    lines.append(f"| | `{judge_b}` = 0 | `{judge_b}` = 1 |\n")
    lines.append(f"|---|---|---|\n")
    lines.append(f"| **`{judge_a}` = 0** | {cm['00']} | {cm['01']} |\n")
    lines.append(f"| **`{judge_a}` = 1** | {cm['10']} | {cm['11']} |\n\n")

    # ── Total score metrics ──────────────────────────────────────────────────
    ts = a["total_score"]
    lines.append("## Total Score Metrics\n\n")
    lines.append(
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| N (score pairs) | {ts['n_cases']} |\n"
        f"| Exact match rate | {_fmt(ts['exact_match_rate'])} |\n"
        f"| Mean absolute difference | {_fmt(ts['mean_absolute_difference'])} |\n"
        f"| Pearson r | {_fmt(ts['pearson_correlation'])} |\n"
        f"| Spearman r | {_fmt(ts['spearman_correlation'])} |\n"
        f"| Quadratic weighted kappa | {_fmt(ts['quadratic_weighted_kappa'])} |\n\n"
    )

    return "".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract paired best entries per judge and compute alignment metrics."
    )
    parser.add_argument("--pairs_config", required=True,
                        help="Path to the merged alignment config JSON.")
    parser.add_argument("--output_path", required=True,
                        help="Output JSON file path.")
    parser.add_argument("--base_dir", default=None,
                        help="Base directory for resolving relative paths.")
    parser.add_argument("--no_alignment", action="store_true",
                        help="Skip alignment computation. winner_aligned, winner_distribution, "
                             "and alignment_summary will not be included in the output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.pairs_config, "r", encoding="utf-8") as f:
        pairs_config = json.load(f)

    base_dir = args.base_dir or os.getcwd()
    judges = pairs_config["all_judges"]
    critics = pairs_config["all_critics"]

    # Determine whether to run alignment
    do_alignment = not args.no_alignment
    if len(judges) == 1:
        if not args.no_alignment:
            print(
                "[WARNING] only one judge found in all_judges. Alignment requires at least two judges. "
                "Alignment will be skipped. Pass --no_alignment to suppress this warning."
            )
        do_alignment = False

    results = extract_pairs_for_alignment(pairs_config, base_dir=base_dir, do_alignment=do_alignment)

    output = {
        "source_config": pairs_config,
        "results": results,
    }

    if do_alignment:
        winner_distribution = compute_winner_distribution(results, judges)
        alignment_summary = compute_alignment_summary(results, judges, critics)
        output["winner_distribution"] = winner_distribution
        output["alignment_summary"] = alignment_summary

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"[INFO] Extracted {len(results)} case result(s) across {len(pairs_config['pairs'])} pair(s).")
    print(f"[INFO] Wrote output to: {os.path.abspath(args.output_path)}")

    if do_alignment:
        for judge in judges:
            print(f"[INFO] Winner distribution ({judge}): {winner_distribution[judge]}")
        winner_align_count = sum(1 for r in results if r["winner_aligned"])
        print(f"[INFO] Winner alignment: {winner_align_count}/{len(results)} cases agree")
        a = alignment_summary
        print(
            f"[INFO] Winner agreement rate: {a['winner_agreement_rate']:.4f}, "
            f"kappa: {a['winner_cohen_kappa']:.4f}"
        )

        report_path = os.path.splitext(os.path.abspath(args.output_path))[0] + ".md"
        report_md = build_alignment_report_md(
            alignment_summary,
            winner_distribution,
            results,
            os.path.basename(args.pairs_config),
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)
        print(f"[INFO] Alignment report written to: {report_path}")


if __name__ == "__main__":
    main()
