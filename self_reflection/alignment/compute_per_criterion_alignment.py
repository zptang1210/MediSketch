#!/usr/bin/env python3
"""
Compute per-criterion-group alignment between human pairwise preferences
and LLM judge scores extracted from self_reflection JSON files.

For each question (Q1–Q100):
  - Human chose Option A or B.
  - Each option has a JSON file with 29 criteria (groups 1–9) under judge_results.
  - For each criterion group, compare the group's verdict with the human's choice.

This yields 9 × 100 = 900 binary alignment data points.

Usage:
    python self_reflection/alignment/compute_per_criterion_alignment.py \
        --human_eval path/to/human_preferences.xlsx \
        --review_md path/to/review.md \
        --output path/to/alignment_per_criterion.md \
        --base_dir /path/to/MediSketch
"""

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict

import openpyxl


# ---------------------------------------------------------------------------
# Statistical helpers (same as in extract_paired_best_entries_for_alignment.py)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_human_eval(xlsx_path: str) -> dict:
    """Return {Q-id: 'A' or 'B'}."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active
    header = None
    result = {}
    for row in ws.iter_rows(values_only=True):
        if header is None:
            header = [str(c).strip() if c is not None else "" for c in row]
            continue
        rd = dict(zip(header, row))
        qid = str(rd.get("id", "")).strip()
        pref = str(rd.get("preference", "")).strip().upper()
        if qid and pref in ("A", "B"):
            result[qid] = pref
    wb.close()
    return result


def parse_review_md(md_path: str) -> dict:
    """
    Parse review.md and return per-question info:
      {Q-id: {"file_A": str, "file_B": str}}
    File paths are as written in the markdown (relative to project root).
    """
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split into question blocks on "### Q{N}"
    # Each block starts with the heading line
    q_pattern = re.compile(r"(### Q\d+\b[^\n]*)", re.MULTILINE)
    parts = q_pattern.split(content)
    # parts: [preamble, heading1, body1, heading2, body2, ...]

    result = {}
    i = 1
    while i < len(parts) - 1:
        heading = parts[i]
        body = parts[i + 1]
        i += 2

        m = re.match(r"### (Q\d+)", heading)
        if not m:
            continue
        qid = m.group(1)

        # Find the Critic & Source details block
        details_m = re.search(
            r"Critic & Source.*?</details>", body, re.DOTALL | re.IGNORECASE
        )
        if not details_m:
            print(f"[WARNING] {qid}: no Critic & Source block found, skipping")
            continue
        details = details_m.group(0)

        # Extract the two File: lines (backtick-quoted paths)
        file_matches = re.findall(r"\*\*File:\*\*\s*`([^`]+)`", details)
        if len(file_matches) < 2:
            print(f"[WARNING] {qid}: could not find two File: paths, skipping")
            continue

        result[qid] = {
            "file_A": file_matches[0].strip(),
            "file_B": file_matches[1].strip(),
        }

    return result


def load_judge_results(json_path: str) -> dict:
    """
    Load a self_reflection or hybrid_reflection JSON and return judge_results
    from the best_attempt.
    Returns {"criteria_evaluation": [...], "total_score": int}
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    best_idx = data.get("best_attempt")
    if best_idx is None:
        raise ValueError(f"{json_path}: missing 'best_attempt'")

    # Support both self_reflection and hybrid_reflection file types
    for history_key in ("self_reflection_history", "hybrid_reflection_history"):
        history = data.get(history_key)
        if isinstance(history, list) and history:
            break
    else:
        raise ValueError(
            f"{json_path}: missing or empty history "
            f"(tried 'self_reflection_history' and 'hybrid_reflection_history')"
        )

    if best_idx >= len(history):
        raise ValueError(f"{json_path}: best_attempt={best_idx} out of range (len={len(history)})")

    jr = history[best_idx].get("judge_results")
    if not jr:
        raise ValueError(f"{json_path}: missing judge_results at attempt {best_idx}")
    return jr


def group_criteria(criteria_evaluation: list) -> dict:
    """
    Group criteria by leading digit of criterion id (e.g. "1.1" → group "1").
    Returns {group_str: sum_of_points}.
    """
    groups = defaultdict(int)
    for item in criteria_evaluation:
        cid = str(item.get("criteria", ""))
        prefix = cid.split(".")[0]
        groups[prefix] += item.get("points", 0)
    return dict(groups)


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_per_criterion_alignment(human: dict, review: dict, base_dir: str) -> list:
    """
    Returns a list of per-question records:
    {
        "qid": str,
        "human_choice": "A" or "B",
        "group_results": {
            "1": {"score_A": int, "score_B": int, "winner": "A"/"B"/"Tie", "aligned": bool},
            ...
        },
        "n_aligned": int,
        "n_groups": int,
    }
    """
    records = []
    common_ids = sorted(
        set(human.keys()) & set(review.keys()),
        key=lambda q: int(re.sub(r"\D", "", q) or 0),
    )

    for qid in common_ids:
        human_choice = human[qid]
        info = review[qid]

        path_a = os.path.join(base_dir, info["file_A"])
        path_b = os.path.join(base_dir, info["file_B"])

        try:
            jr_a = load_judge_results(path_a)
            jr_b = load_judge_results(path_b)
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"[WARNING] {qid}: skipping due to error loading JSONs: {e}")
            continue

        groups_a = group_criteria(jr_a["criteria_evaluation"])
        groups_b = group_criteria(jr_b["criteria_evaluation"])

        all_groups = sorted(set(groups_a.keys()) | set(groups_b.keys()),
                            key=lambda g: int(g))

        group_results = {}
        for g in all_groups:
            sa = groups_a.get(g, 0)
            sb = groups_b.get(g, 0)
            if sa > sb:
                winner = "A"
            elif sb > sa:
                winner = "B"
            else:
                winner = "Tie"
            # Tie always counts as aligned
            aligned = (winner == human_choice) or (winner == "Tie")
            group_results[g] = {
                "score_A": sa,
                "score_B": sb,
                "winner": winner,
                "aligned": aligned,
            }

        n_aligned = sum(1 for v in group_results.values() if v["aligned"])
        records.append({
            "qid": qid,
            "human_choice": human_choice,
            "group_results": group_results,
            "n_aligned": n_aligned,
            "n_groups": len(group_results),
        })

    return records


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def _fmt(value, fmt=".4f") -> str:
    if value is None:
        return "N/A"
    return format(value, fmt)


def build_report(records: list, human_path: str, review_path: str) -> str:
    if not records:
        return "# Per-Criterion Alignment Report\n\nNo data.\n"

    all_groups = sorted(
        set(g for r in records for g in r["group_results"]),
        key=lambda g: int(g),
    )

    # Flatten into (human_choice, group_winner_resolved) pairs for overall metrics
    human_flat = []
    winner_flat = []  # after tie resolution

    # Per-group accumulators
    per_group = {g: {"human": [], "winner": [], "n_ties": 0, "n_agree": 0} for g in all_groups}

    for rec in records:
        hc = rec["human_choice"]
        for g in all_groups:
            gr = rec["group_results"].get(g)
            if gr is None:
                continue
            raw_winner = gr["winner"]
            resolved = hc if raw_winner == "Tie" else raw_winner
            human_flat.append(hc)
            winner_flat.append(resolved)
            pg = per_group[g]
            pg["human"].append(hc)
            pg["winner"].append(resolved)
            if raw_winner == "Tie":
                pg["n_ties"] += 1
            if gr["aligned"]:
                pg["n_agree"] += 1

    n_total = len(human_flat)
    n_ties_total = sum(pg["n_ties"] for pg in per_group.values())
    oa_overall = observed_agreement(human_flat, winner_flat)
    kappa_overall = cohen_kappa(human_flat, winner_flat)

    lines = []
    lines.append("# Per-Criterion-Group Alignment Report: human vs qwen35\n\n")
    lines.append(f"Human eval: `{human_path}`  \n")
    lines.append(f"Review: `{review_path}`  \n")
    lines.append(
        f"Questions: **{len(records)}** × **{len(all_groups)} groups** "
        f"= **{n_total} pairs**\n\n"
    )

    # ── Overall ─────────────────────────────────────────────────────────────
    lines.append("## Overall Alignment (all groups × all questions)\n\n")
    lines.append(
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| Total pairs | {n_total} |\n"
        f"| Ties (counted as aligned) | {n_ties_total} "
        f"({_fmt(n_ties_total / n_total if n_total else None, '.1%')}) |\n"
        f"| Observed agreement | {_fmt(oa_overall)} |\n"
        f"| Cohen's kappa | {_fmt(kappa_overall)} |\n\n"
    )

    # ── Per-group ────────────────────────────────────────────────────────────
    lines.append("## Per-Criterion-Group Breakdown\n\n")
    lines.append(
        "| Group | N | Ties | Agrees | Agreement | Cohen's κ |\n"
        "|-------|---|------|--------|-----------|----------|\n"
    )
    for g in all_groups:
        pg = per_group[g]
        n_g = len(pg["human"])
        oa_g = observed_agreement(pg["human"], pg["winner"])
        k_g = cohen_kappa(pg["human"], pg["winner"])
        lines.append(
            f"| {g}.x | {n_g} | {pg['n_ties']} | {pg['n_agree']} "
            f"| {_fmt(oa_g)} | {_fmt(k_g)} |\n"
        )
    lines.append("\n")

    # ── Per-question summary ─────────────────────────────────────────────────
    lines.append("## Per-Question Summary\n\n")
    lines.append(
        f"| Q# | Human | Groups Aligned / {len(all_groups)} | "
        f"{'  '.join(f'G{g}' for g in all_groups)} |\n"
    )
    sep = "|-----|-------|" + "----|" * (1 + len(all_groups))
    lines.append(sep + "\n")

    for rec in records:
        hc = rec["human_choice"]
        n_al = rec["n_aligned"]
        n_gr = rec["n_groups"]
        group_cells = ""
        for g in all_groups:
            gr = rec["group_results"].get(g)
            if gr is None:
                group_cells += " — |"
            else:
                sym = "✓" if gr["aligned"] else "✗"
                w = gr["winner"]
                group_cells += f" {sym}({w}) |"
        lines.append(f"| {rec['qid']} | {hc} | {n_al}/{n_gr} |{group_cells}\n")

    lines.append("\n")

    # ── Detailed per-question group scores ──────────────────────────────────
    lines.append("## Detailed Per-Question Group Scores\n\n")
    lines.append(
        f"| Q# | Human | Group | Score A | Score B | Winner | Aligned |\n"
        f"|-----|-------|-------|---------|---------|--------|----------|\n"
    )
    for rec in records:
        hc = rec["human_choice"]
        for g in all_groups:
            gr = rec["group_results"].get(g)
            if gr is None:
                continue
            al_str = "yes" if gr["aligned"] else "no"
            lines.append(
                f"| {rec['qid']} | {hc} | {g}.x "
                f"| {gr['score_A']} | {gr['score_B']} | {gr['winner']} | {al_str} |\n"
            )

    return "".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-criterion-group human–LLM alignment."
    )
    parser.add_argument("--human_eval", required=True,
                        help="Path to human eval xlsx.")
    parser.add_argument("--review_md", required=True,
                        help="Path to review.md with Critic & Source blocks.")
    parser.add_argument("--output", required=True,
                        help="Output markdown report path.")
    parser.add_argument("--base_dir", default=None,
                        help="Base directory for resolving JSON file paths "
                             "(default: current working directory).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = args.base_dir or os.getcwd()

    print(f"[INFO] Reading human eval: {args.human_eval}")
    human = parse_human_eval(args.human_eval)
    print(f"[INFO] Loaded {len(human)} human preferences.")

    print(f"[INFO] Parsing review.md: {args.review_md}")
    review = parse_review_md(args.review_md)
    print(f"[INFO] Parsed {len(review)} question blocks from review.md.")

    print(f"[INFO] Computing per-criterion alignment (base_dir={base_dir}) ...")
    records = compute_per_criterion_alignment(human, review, base_dir)
    print(f"[INFO] Processed {len(records)} questions.")

    if records:
        all_groups = sorted(
            set(g for r in records for g in r["group_results"]),
            key=lambda g: int(g),
        )
        n_pairs = len(records) * len(all_groups)
        print(f"[INFO] Total alignment pairs: {len(records)} × {len(all_groups)} = {n_pairs}")
        n_aligned = sum(r["n_aligned"] for r in records)
        print(f"[INFO] Overall aligned: {n_aligned}/{n_pairs} "
              f"({n_aligned / n_pairs:.1%})")

    report = build_report(records, args.human_eval, args.review_md)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[INFO] Report written to: {args.output}")


if __name__ == "__main__":
    main()
