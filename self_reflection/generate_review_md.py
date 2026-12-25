#!/usr/bin/env python3
"""
Generate human-review Markdown files from a paired_best_entries JSON.

Usage:
    python generate_review_md.py <input.json> --judge gpt-5.4 [--output-path <dir>] [options]

Outputs three files to --output-path (defaults to same folder as input):
    review.md         — comparisons with answers/sources
    human_eval.md     — comparisons without answers (for human reviewers)
    answer_sheet.md   — summary table
"""

import argparse
import json
import os
import random
import re
import shutil
import sys


# ---------------------------------------------------------------------------
# Experiment-type helpers
# ---------------------------------------------------------------------------

def detect_exp_type_key(dir_path: str) -> str:
    """Extract experiment type key from result directory basename.

    Examples:
        "results_exp_self_reflection_12_gpt-5-nano_..._53666987" -> "self_reflection_12"
        "results_exp_hybrid_reflection_2_6_gpt-5.2_..._53667010" -> "hybrid_reflection_2_6"
    """
    basename = os.path.basename(os.path.normpath(dir_path))
    # Strip leading "results_exp_"
    if basename.startswith("results_exp_"):
        basename = basename[len("results_exp_"):]
    tokens = basename.split("_")
    # Take tokens until we hit one that looks like a model name
    key_tokens = []
    for tok in tokens:
        if "gpt" in tok.lower() or "medgemma" in tok.lower():
            break
        key_tokens.append(tok)
    return "_".join(key_tokens) if key_tokens else basename


def format_exp_title(key: str) -> str:
    """Convert experiment type key to human-readable title."""
    mapping = {
        "self_reflection_12": "Self Reflection ×12",
        "hybrid_reflection_2_6": "Hybrid Reflection 2+6",
        "hybrid_reflection_3_4": "Hybrid Reflection 3+4",
        "hybrid_reflection_4_3": "Hybrid Reflection 4+3",
        "hybrid_reflection_6_2": "Hybrid Reflection 6+2",
        "bestOfN_12": "Best-of-N ×12",
    }
    if key in mapping:
        return mapping[key]
    return key.replace("_", " ").title()


def extract_trial_number(path: str) -> str:
    """Parse trial number from path, e.g. '.../trial_1/...' -> 'T1'."""
    m = re.search(r"trial_(\d+)", path)
    return f"T{m.group(1)}" if m else "T?"


# ---------------------------------------------------------------------------
# Grouping helpers
# ---------------------------------------------------------------------------

def get_exp_type_for_result(result: dict, source_config: dict) -> str:
    """Determine exp_type_key for a result using source_config pairs."""
    pairs = source_config.get("pairs", [])
    pair_idx = result["pair_idx"]
    if pair_idx >= len(pairs):
        return "unknown"
    pair = pairs[pair_idx]
    # Use first judge, first critic to get a representative dir path
    first_judge = next(iter(pair))
    first_critic = next(iter(pair[first_judge]))
    dir_path = pair[first_judge][first_critic]
    return detect_exp_type_key(dir_path)


def group_results(results: list, source_config: dict) -> list:
    """Group results by (exp_type_key, case_num), preserving first-seen order.

    Injects '_exp_type_key' and '_exp_title' into each result dict.
    Returns list of groups; each group is a list of result dicts.
    """
    from collections import OrderedDict

    groups_dict: OrderedDict = OrderedDict()

    for result in results:
        exp_type_key = get_exp_type_for_result(result, source_config)
        result["_exp_type_key"] = exp_type_key
        result["_exp_title"] = format_exp_title(exp_type_key)
        key = (exp_type_key, result["case"])
        if key not in groups_dict:
            groups_dict[key] = []
        groups_dict[key].append(result)

    return list(groups_dict.values())


# ---------------------------------------------------------------------------
# Project root / criteria
# ---------------------------------------------------------------------------

def load_criteria(project_root: str) -> str:
    criteria_path = os.path.join(
        project_root, "self_reflection/alignment/human_friendly_criteria.md"
    )
    if not os.path.isfile(criteria_path):
        return ""
    with open(criteria_path) as f:
        return f.read()


def get_project_root_from_json(json_path: str) -> str:
    candidate = os.path.dirname(os.path.abspath(json_path))
    for _ in range(10):
        if os.path.isdir(os.path.join(candidate, "self_reflection")):
            return candidate
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        candidate = parent
    return os.getcwd()


# ---------------------------------------------------------------------------
# File utilities
# ---------------------------------------------------------------------------

def safe_copy(src: str, dst: str) -> bool:
    if not os.path.isfile(src):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return True


def foldable(summary: str, content: str) -> str:
    return f"<details><summary>{summary}</summary>\n\n{content}\n\n</details>\n\n"


def write_md(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------------------------------------------------------------------
# Medical report section (shared across items in a group)
# ---------------------------------------------------------------------------

def build_medical_report_section(
    item: dict,
    judge_name: str,
    project_root: str,
    images_dir: str,
    images_rel: str,
) -> str:
    """Render the medical report section for a result item."""
    pair_idx = item["pair_idx"]
    case = item["case"]
    judge_data = item["judge_results"].get(judge_name, {})
    raw_data = judge_data.get("raw_data", {})

    medical_report_items = None
    for critic, cdata in raw_data.items():
        record_fpath_rel = cdata["record_fpath"]
        record_fpath_abs = os.path.join(project_root, record_fpath_rel)
        if os.path.isfile(record_fpath_abs):
            with open(record_fpath_abs) as f:
                record_data = json.load(f)
            medical_report_items = record_data.get("medical_report", [])
            break

    parts = ["### Medical Report\n\n"]
    if medical_report_items:
        img_counter = 0
        for part in medical_report_items:
            t = part.get("type")
            if t == "text":
                parts.append(part.get("text", "") + "\n\n")
            elif t == "input_image":
                src = part.get("image_path", "")
                if src and os.path.isfile(src):
                    ext = os.path.splitext(src)[1]
                    dst_name = f"report_pair{pair_idx}_case{case}_img{img_counter}{ext}"
                    dst_abs = os.path.join(images_dir, dst_name)
                    safe_copy(src, dst_abs)
                    rel_path = os.path.join(images_rel, dst_name).replace("\\", "/")
                    parts.append(f"![]({rel_path})\n\n")
                else:
                    parts.append(f"> *(image not found: {src})*\n\n")
                img_counter += 1
    else:
        parts.append("> *(medical report not available)*\n\n")

    return "".join(parts)


# ---------------------------------------------------------------------------
# Comparison block (one pair comparison, without medical report)
# ---------------------------------------------------------------------------

def build_comparison_block(
    item: dict,
    q_num: int,
    judge_name: str,
    project_root: str,
    images_dir: str,
    images_rel: str,
    rng: random.Random,
    include_answers: bool,
) -> tuple:
    """Render one comparison block (no medical report). Returns (md_str, answer_entry)."""

    pair_idx = item["pair_idx"]
    case = item["case"]
    exp_title = item.get("_exp_title", "")
    judge_data = item["judge_results"].get(judge_name)
    if judge_data is None:
        md = f"> **WARNING**: judge `{judge_name}` not found in pair={pair_idx} case={case}\n\n"
        return md, None

    winner_critic = judge_data["winner"]
    raw_data = judge_data["raw_data"]
    critics = list(raw_data.keys())

    # Shuffle critics to assign Option A / Option B
    shuffled = critics[:]
    rng.shuffle(shuffled)
    option_a_critic = shuffled[0]
    option_b_critic = shuffled[1]

    # Extract trial numbers from record paths
    trial_a = extract_trial_number(raw_data[option_a_critic]["record_fpath"])
    trial_b = extract_trial_number(raw_data[option_b_critic]["record_fpath"])

    # Load patient question from first available record
    patient_question = None
    for critic in critics:
        fpath = os.path.join(project_root, raw_data[critic]["record_fpath"])
        if os.path.isfile(fpath):
            with open(fpath) as f:
                rd = json.load(f)
            conv = rd.get("conversation", [])
            if conv:
                patient_question = conv[0] if isinstance(conv[0], str) else None
            break

    # Heading
    if include_answers:
        heading = (
            f"### Q{q_num} — {option_a_critic} ({trial_a}) vs "
            f"{option_b_critic} ({trial_b})\n\n"
        )
    else:
        heading = f"### Q{q_num}\n\n"

    # Patient question
    if patient_question:
        pq_section = f"#### Patient Question\n\n{patient_question.strip()}\n\n"
    else:
        pq_section = "> *(patient question not available)*\n\n"

    # Build Option A and Option B blocks
    option_blocks = []
    for label, critic in [("Option A", option_a_critic), ("Option B", option_b_critic)]:
        cdata = raw_data[critic]
        entry = cdata["entry"]
        record_fpath_rel = cdata["record_fpath"]
        gen_image_rel = entry.get("gen_image_path", "")
        gen_image_abs = os.path.join(
            project_root, os.path.dirname(record_fpath_rel), gen_image_rel
        )
        edited_response = entry.get("edited_response", "")

        ext = os.path.splitext(gen_image_abs)[1] or ".png"
        trial = trial_a if critic == option_a_critic else trial_b
        dst_name = f"gen_Q{q_num}_{label.replace(' ', '')}_{critic.replace('-', '_')}_{trial}{ext}"
        dst_abs = os.path.join(images_dir, dst_name)
        if safe_copy(gen_image_abs, dst_abs):
            rel_path = os.path.join(images_rel, dst_name).replace("\\", "/")
            img_md = f"![]({rel_path})\n\n"
        else:
            img_md = f"> *(generated image not found: {gen_image_abs})*\n\n"

        # Entry location label
        fname = os.path.basename(record_fpath_rel)
        if "bestOfN" in fname:
            entry_loc = "candidates[ rank == 1 ]"
        elif "hybrid_reflection" in fname:
            entry_loc = "hybrid_reflection_history[ best_attempt ]"
        else:
            entry_loc = "self_reflection_history[ best_attempt ]"

        block = f"#### {label}\n\n" + img_md + edited_response.strip() + "\n\n"
        option_blocks.append((label, critic, trial, block, record_fpath_rel, entry_loc, entry))

    # Determine winner label and scores
    if winner_critic == "tie":
        winner_label = f"Tie ({option_a_critic} / {option_b_critic})"
        winner_option = "Tie"
    elif winner_critic == option_a_critic:
        winner_label = f"Option A ({option_a_critic})"
        winner_option = f"Option A ({option_a_critic})"
    else:
        winner_label = f"Option B ({option_b_critic})"
        winner_option = f"Option B ({option_b_critic})"

    # Scores
    def get_score(critic):
        entry = raw_data[critic]["entry"]
        return entry.get("judge_results", {}).get("total_score", "N/A")

    score_a = get_score(option_a_critic)
    score_b = get_score(option_b_critic)

    # Assemble MD
    parts = [heading, pq_section]
    for _, _, _, block, _, _, _ in option_blocks:
        parts.append(block)

    if include_answers:
        parts.append(foldable(f"\U0001f3c6 Winner", winner_label))
        source_lines = []
        for label, critic, trial, _, rfpath, entry_loc, _ in option_blocks:
            score = score_a if label == "Option A" else score_b
            source_lines.append(
                f"**{label}:** `{critic}` ({trial})  \n"
                f"**Score (gpt-5.4):** {score}  \n"
                f"**File:** `{rfpath}`  \n"
                f"**Entry:** `{entry_loc}`"
            )
        parts.append(foldable("\U0001f50d Critic & Source", "\n\n---\n\n".join(source_lines)))
    else:
        parts.append("**Which response is better? ○ A ○ B**\n\n")
        parts.append("**Comments:** _______________________________________________\n\n")

    full_title = f"{exp_title} — Case {case} — Q{q_num}"
    answer_entry = {
        "q_num": q_num,
        "full_title": full_title,
        "option_a": f"{option_a_critic} ({trial_a})",
        "score_a": score_a,
        "option_b": f"{option_b_critic} ({trial_b})",
        "score_b": score_b,
        "judge_winner": winner_option,
    }

    return "".join(parts), answer_entry


# ---------------------------------------------------------------------------
# Grouped MD builder
# ---------------------------------------------------------------------------

def build_grouped_md(
    groups: list,
    judge_name: str,
    project_root: str,
    images_dir: str,
    images_rel: str,
    rng: random.Random,
    include_answers: bool,
) -> tuple:
    """Build the full body MD for all groups. Returns (md_str, list[answer_entry])."""
    parts = []
    answer_entries = []
    q_counter = 1

    for group in groups:
        first = group[0]
        exp_title = first.get("_exp_title", "")
        case_num = first["case"]

        # Group header
        parts.append(f"---\n\n## {exp_title} — Case {case_num}\n\n")

        # Medical report once per group
        parts.append(build_medical_report_section(first, judge_name, project_root, images_dir, images_rel))
        parts.append("---\n\n")

        # Individual comparisons
        for item in group:
            block, answer_entry = build_comparison_block(
                item, q_counter, judge_name, project_root, images_dir, images_rel, rng, include_answers
            )
            parts.append(block)
            if answer_entry:
                answer_entries.append(answer_entry)
            q_counter += 1

    return "".join(parts), answer_entries


# ---------------------------------------------------------------------------
# Answer sheet
# ---------------------------------------------------------------------------

def build_answer_sheet(answer_entries: list) -> str:
    header = (
        "# Answer Sheet\n\n"
        "| Q# | Title | Option A | Score A | Option B | Score B | Judge Pick |\n"
        "|----|-------|----------|---------|----------|---------|------------|\n"
    )
    rows = []
    for ae in answer_entries:
        rows.append(
            f"| Q{ae['q_num']} "
            f"| {ae['full_title']} "
            f"| {ae['option_a']} "
            f"| {ae['score_a']} "
            f"| {ae['option_b']} "
            f"| {ae['score_b']} "
            f"| {ae['judge_winner']} |\n"
        )
    return header + "".join(rows)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate human-review MD from paired-best-entries JSON")
    parser.add_argument("input", help="Path to paired_best_entries JSON")
    parser.add_argument("--judge", required=True, help="Judge name to use, e.g. gpt-5.4")
    parser.add_argument("--output-path", default=None, help="Output directory (defaults to <input_stem>/ next to input)")
    parser.add_argument("--project-root", default=None, help="Project root (auto-detected if omitted)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    parser.add_argument("--group-cases", action="store_true", help="Group same patient cases together")
    args = parser.parse_args()

    json_path = os.path.abspath(args.input)

    if args.output_path:
        output_dir = os.path.abspath(args.output_path)
    else:
        stem = os.path.splitext(os.path.basename(json_path))[0]
        output_dir = os.path.join(os.path.dirname(json_path), stem)
    output_review = os.path.join(output_dir, "review.md")
    output_eval = os.path.join(output_dir, "human_eval.md")
    output_as = os.path.join(output_dir, "answer_sheet.md")

    project_root = args.project_root
    if project_root is None:
        project_root = get_project_root_from_json(json_path)
    project_root = os.path.abspath(project_root)
    print(f"Project root: {project_root}", file=sys.stderr)

    images_dir = os.path.join(output_dir, "images")
    images_rel = "images"
    os.makedirs(images_dir, exist_ok=True)

    with open(json_path) as f:
        data = json.load(f)

    source_config = data.get("source_config", {})
    results = data.get("results", [])

    if args.group_cases:
        groups = group_results(results, source_config)
    else:
        # Inject exp info even without grouping so titles work
        for r in results:
            key = get_exp_type_for_result(r, source_config)
            r["_exp_type_key"] = key
            r["_exp_title"] = format_exp_title(key)
        groups = [[r] for r in results]

    criteria = load_criteria(project_root)
    criteria_block = criteria.strip() + "\n\n---\n\n" if criteria else ""

    # ── Review MD (with answers) ─────────────────────────────────────────────
    rng1 = random.Random(args.seed)
    review_body, answer_entries = build_grouped_md(
        groups, args.judge, project_root, images_dir, images_rel, rng1, include_answers=True
    )
    review_header = (
        criteria_block
        + f"# Human Review — Judge: {args.judge}\n\n"
        + f"Source: `{os.path.basename(json_path)}`\n\n"
        + f"Total comparisons: {len(answer_entries)}\n\n"
    )
    write_md(output_review, review_header + review_body)
    print(f"Review MD:      {output_review}", file=sys.stderr)

    # ── Eval MD (no answers) ─────────────────────────────────────────────────
    rng2 = random.Random(args.seed)  # same seed → same shuffle
    eval_body, _ = build_grouped_md(
        groups, args.judge, project_root, images_dir, images_rel, rng2, include_answers=False
    )
    eval_header = (
        criteria_block
        + "# Human Evaluation\n\n"
        + f"Source: `{os.path.basename(json_path)}`\n\n"
        + f"Total comparisons: {len(answer_entries)}\n\n"
    )
    write_md(output_eval, eval_header + eval_body)
    print(f"Eval MD:        {output_eval}", file=sys.stderr)

    # ── Answer sheet ─────────────────────────────────────────────────────────
    write_md(output_as, build_answer_sheet(answer_entries))
    print(f"Answer sheet:   {output_as}", file=sys.stderr)

    print(f"\nDone. {len(answer_entries)} comparison(s) processed.", file=sys.stderr)


if __name__ == "__main__":
    main()
