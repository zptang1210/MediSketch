#!/usr/bin/env python3
"""
Compute alignment metrics between human pairwise preferences and LLM judge preferences.

Human eval: an xlsx file with columns `id` (Q1–Q100) and `preference` (A or B).
LLM eval:   one or more markdown files with a table whose last column `Judge Pick`
            contains "Option A (...)", "Option B (...)", or "Tie".

One Markdown report is written per LLM eval file.

Usage:
    python self_reflection/alignment/compute_human_llm_alignment.py \
        --human_eval path/to/human_preferences.xlsx \
        --llm_evals path/to/answer_sheet_gpt-5.4.md path/to/answer_sheet_qwen3.5-397b.md \
        --output_dir path/to/output/
"""

import argparse
import math
import os
import re
import sys
from collections import Counter

import openpyxl


# ---------------------------------------------------------------------------
# Statistical helpers (copied from extract_paired_best_entries_for_alignment.py
# to keep this script self-contained)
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
    """Return {Q-id: preference} where preference is 'A' or 'B'."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active

    header = None
    result = {}
    for row in ws.iter_rows(values_only=True):
        if header is None:
            header = [str(c).strip() if c is not None else "" for c in row]
            continue
        row_dict = dict(zip(header, row))
        qid = str(row_dict.get("id", "")).strip()
        pref = str(row_dict.get("preference", "")).strip().upper()
        if qid and pref in ("A", "B"):
            result[qid] = pref

    wb.close()
    return result


def parse_llm_eval(md_path: str) -> dict:
    """Return {Q-id: raw_pick} where raw_pick is 'A', 'B', or 'Tie'."""
    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Find the header row that contains both 'Q#' and 'Judge Pick'
    header_idx = None
    col_q = None
    col_pick = None
    for i, line in enumerate(lines):
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        # cells[0] is empty (before first |), cells[-1] is empty (after last |)
        cells = [c for c in cells if c != ""]
        lower_cells = [c.lower() for c in cells]
        if "q#" in lower_cells and "judge pick" in lower_cells:
            header_idx = i
            col_q = lower_cells.index("q#")
            col_pick = lower_cells.index("judge pick")
            break

    if header_idx is None:
        raise ValueError(f"{md_path}: could not find header row with 'Q#' and 'Judge Pick'")

    result = {}
    for line in lines[header_idx + 1:]:
        if "|" not in line:
            continue
        # Skip separator rows (e.g., |---|---|...)
        stripped = line.strip().replace("|", "").replace("-", "").replace(" ", "")
        if not stripped:
            continue

        cells = [c.strip() for c in line.split("|")]
        cells = [c for c in cells if c != ""]
        if len(cells) <= max(col_q, col_pick):
            continue

        qid = cells[col_q].strip()
        raw_pick = cells[col_pick].strip()

        # Parse: "Option A (model)", "Option B (model)", or "Tie"
        m = re.match(r"Option\s+([AB])", raw_pick, re.IGNORECASE)
        if m:
            pick = m.group(1).upper()
        elif raw_pick.lower() == "tie":
            pick = "Tie"
        else:
            # Try to rescue if cell is just "A" or "B"
            if raw_pick.upper() in ("A", "B"):
                pick = raw_pick.upper()
            else:
                print(f"[WARNING] {md_path}: unrecognised Judge Pick {raw_pick!r} for {qid}, skipping")
                continue

        result[qid] = pick

    return result


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_alignment(human: dict, llm: dict):
    """
    Returns a dict with:
      - per_case: list of {qid, human, llm_raw, llm_resolved, aligned}
      - n_total, n_ties, n_agree_exact, n_disagree
      - human_dist, llm_dist (Counter)
      - with_ties: {observed_agreement, cohen_kappa, n}
      - excl_ties: {observed_agreement, cohen_kappa, n}
    """
    common_ids = sorted(set(human.keys()) & set(llm.keys()),
                        key=lambda q: int(re.sub(r"\D", "", q) or 0))

    per_case = []
    human_labels = []
    llm_raw_labels = []
    llm_resolved_labels = []

    for qid in common_ids:
        h = human[qid]        # A or B
        l_raw = llm[qid]      # A, B, or Tie

        # Tie resolution: treat tie as agreeing with human
        l_resolved = h if l_raw == "Tie" else l_raw
        aligned = (h == l_resolved)

        per_case.append({
            "qid": qid,
            "human": h,
            "llm_raw": l_raw,
            "llm_resolved": l_resolved,
            "aligned": aligned,
        })
        human_labels.append(h)
        llm_raw_labels.append(l_raw)
        llm_resolved_labels.append(l_resolved)

    n_total = len(per_case)
    n_ties = sum(1 for r in per_case if r["llm_raw"] == "Tie")
    n_agree_exact = sum(1 for r in per_case if r["human"] == r["llm_raw"])
    n_disagree = n_total - n_ties - n_agree_exact

    human_dist = Counter(human_labels)
    llm_dist = Counter(llm_raw_labels)

    # Metrics with ties resolved (tie → human's label → always agrees)
    with_ties = {
        "n": n_total,
        "observed_agreement": observed_agreement(human_labels, llm_resolved_labels),
        "cohen_kappa": cohen_kappa(human_labels, llm_resolved_labels),
    }

    # Metrics excluding tie rows
    pairs_excl = [(h, l) for h, l, raw in zip(human_labels, llm_resolved_labels, llm_raw_labels)
                  if raw != "Tie"]
    if pairs_excl:
        hs_excl, ls_excl = zip(*pairs_excl)
        hs_excl, ls_excl = list(hs_excl), list(ls_excl)
    else:
        hs_excl, ls_excl = [], []

    excl_ties = {
        "n": len(hs_excl),
        "observed_agreement": observed_agreement(hs_excl, ls_excl),
        "cohen_kappa": cohen_kappa(hs_excl, ls_excl),
    }

    return {
        "per_case": per_case,
        "n_total": n_total,
        "n_ties": n_ties,
        "n_agree_exact": n_agree_exact,
        "n_disagree": n_disagree,
        "human_dist": human_dist,
        "llm_dist": llm_dist,
        "with_ties": with_ties,
        "excl_ties": excl_ties,
    }


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def _fmt(value, fmt=".4f") -> str:
    if value is None:
        return "N/A"
    return format(value, fmt)


def build_report(result: dict, human_path: str, llm_path: str, llm_name: str) -> str:
    n = result["n_total"]
    n_ties = result["n_ties"]
    n_agree = result["n_agree_exact"]
    n_disagree = result["n_disagree"]
    hd = result["human_dist"]
    ld = result["llm_dist"]
    wt = result["with_ties"]
    et = result["excl_ties"]

    lines = []
    lines.append(f"# Human–LLM Alignment Report: human vs `{llm_name}`\n\n")
    lines.append(f"Human eval: `{human_path}`  \n")
    lines.append(f"LLM eval:   `{llm_path}`  \n")
    lines.append(f"Total cases: **{n}**\n\n")

    # ── Summary statistics ──────────────────────────────────────────────────
    lines.append("## Summary Statistics\n\n")
    lines.append(
        f"| Statistic | Value |\n"
        f"|-----------|-------|\n"
        f"| Total cases | {n} |\n"
        f"| LLM ties | {n_ties} ({_fmt(n_ties / n if n else None, '.1%')}) |\n"
        f"| Exact agrees (no ties) | {n_agree} ({_fmt(n_agree / n if n else None, '.1%')}) |\n"
        f"| Disagrees | {n_disagree} ({_fmt(n_disagree / n if n else None, '.1%')}) |\n\n"
    )

    lines.append("### Preference Distributions\n\n")
    lines.append(
        f"| Judge | Option A | Option B | Tie |\n"
        f"|-------|----------|----------|-----|\n"
        f"| Human | {hd.get('A', 0)} ({_fmt(hd.get('A', 0) / n if n else None, '.1%')}) "
        f"| {hd.get('B', 0)} ({_fmt(hd.get('B', 0) / n if n else None, '.1%')}) | — |\n"
        f"| `{llm_name}` | {ld.get('A', 0)} ({_fmt(ld.get('A', 0) / n if n else None, '.1%')}) "
        f"| {ld.get('B', 0)} ({_fmt(ld.get('B', 0) / n if n else None, '.1%')}) "
        f"| {ld.get('Tie', 0)} ({_fmt(ld.get('Tie', 0) / n if n else None, '.1%')}) |\n\n"
    )

    # ── Agreement with ties resolved ────────────────────────────────────────
    lines.append("## Winner-Level Agreement (ties resolved as match)\n\n")
    lines.append("> Tie in LLM output is treated as agreeing with the human's choice.\n\n")
    lines.append(
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| N | {wt['n']} |\n"
        f"| Observed agreement | {_fmt(wt['observed_agreement'])} |\n"
        f"| Cohen's kappa | {_fmt(wt['cohen_kappa'])} |\n\n"
    )

    # ── Agreement excluding ties ─────────────────────────────────────────────
    lines.append("## Winner-Level Agreement (ties excluded)\n\n")
    lines.append("> Tie cases are removed entirely before computing metrics.\n\n")
    lines.append(
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| N (non-tie cases) | {et['n']} |\n"
        f"| Observed agreement | {_fmt(et['observed_agreement'])} |\n"
        f"| Cohen's kappa | {_fmt(et['cohen_kappa'])} |\n\n"
    )

    # ── Per-case comparison ──────────────────────────────────────────────────
    lines.append("## Per-Case Comparison\n\n")
    lines.append(f"| Q# | Human | LLM Raw | Aligned |\n")
    lines.append(f"|-------|-------|---------|----------|\n")
    for row in result["per_case"]:
        aligned_str = "yes" if row["aligned"] else "no"
        lines.append(
            f"| {row['qid']} | {row['human']} | {row['llm_raw']} | {aligned_str} |\n"
        )
    lines.append("\n")

    return "".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute human–LLM preference alignment metrics."
    )
    parser.add_argument("--human_eval", required=True,
                        help="Path to human eval xlsx file.")
    parser.add_argument("--llm_evals", nargs="+", required=True,
                        help="Path(s) to LLM eval markdown file(s).")
    parser.add_argument("--output_dir", default=None,
                        help="Directory to write reports (default: same dir as this script).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_dir = args.output_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Reading human eval: {args.human_eval}")
    human = parse_human_eval(args.human_eval)
    print(f"[INFO] Loaded {len(human)} human preference entries.")

    for llm_path in args.llm_evals:
        print(f"\n[INFO] Processing LLM eval: {llm_path}")
        llm = parse_llm_eval(llm_path)
        print(f"[INFO] Loaded {len(llm)} LLM preference entries.")

        # Derive a clean name from the filename, e.g. "answer_sheet_gpt-5.4.md" → "gpt-5.4"
        base = os.path.splitext(os.path.basename(llm_path))[0]
        llm_name = re.sub(r"^answer_sheet_", "", base)

        result = compute_alignment(human, llm)

        wt = result["with_ties"]
        et = result["excl_ties"]
        print(f"[INFO] N={result['n_total']}, ties={result['n_ties']}, "
              f"exact_agrees={result['n_agree_exact']}, disagrees={result['n_disagree']}")
        print(f"[INFO] Agreement (ties resolved): {_fmt(wt['observed_agreement'])}, "
              f"kappa: {_fmt(wt['cohen_kappa'])}")
        print(f"[INFO] Agreement (ties excluded, N={et['n']}): {_fmt(et['observed_agreement'])}, "
              f"kappa: {_fmt(et['cohen_kappa'])}")

        report = build_report(result, args.human_eval, llm_path, llm_name)
        out_path = os.path.join(output_dir, f"alignment_human_vs_{llm_name}.md")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"[INFO] Report written to: {out_path}")


if __name__ == "__main__":
    main()
