"""
rejudge_results.py

Re-runs judgement on an existing experiment result folder using a new (or the
same) judge backend, without re-running the expensive image-generation and
critic steps. Supports bestOfN, self_reflection, and hybrid_reflection folders.

Usage example:
    python self_reflection/rejudge_results.py \
        --input_dir  self_reflection/results/results_exp_hybrid_reflection_2_6_gpt-5.2_gpt-5.2_gpt-5.4 \
        --judge_backend_type gpt-5.1 \
        [--output_dir path/to/output] \
        [--project_root /path/to/project/root]
"""

import os
import sys
import json
import glob
import shutil
import argparse
import traceback
import copy
from pathlib import Path
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.backend_factory import backend_factory
from self_reflection.self_reflection_utils import save_results_to_markdown
from judge.judge_response_by_scoring import judge_response_by_scoring
from judge.judge_utils import output_judgement


# ---------------------------------------------------------------------------
# Path resolution helpers
# ---------------------------------------------------------------------------

def resolve_image_path(stored_path, input_dir, project_root=None):
    """Try several strategies to locate an image from a stored (possibly relative) path."""
    if stored_path is None:
        return None

    # Strategy 1: absolute path that exists
    if os.path.isabs(stored_path) and os.path.exists(stored_path):
        return stored_path

    # Strategy 2: relative to input_dir (e.g. "gen_images/foo.png")
    candidate = os.path.join(input_dir, stored_path)
    if os.path.exists(candidate):
        return candidate

    # Strategy 3: relative to project_root
    if project_root:
        candidate = os.path.join(project_root, stored_path)
        if os.path.exists(candidate):
            return candidate

    # Strategy 4: basename inside input_dir/gen_images
    basename = os.path.basename(stored_path)
    candidate = os.path.join(input_dir, "gen_images", basename)
    if os.path.exists(candidate):
        return candidate

    # Strategy 5: relative to CWD
    if os.path.exists(stored_path):
        return stored_path

    return None  # could not find


def to_gen_images_relative_path(resolved_path, input_dir):
    """Return a path relative to input_dir, e.g. 'gen_images/foo.png'.
    Because gen_images is copied verbatim into output_dir, this same relative
    path is valid from output_dir as well.
    Falls back to the resolved path unchanged if relpath fails."""
    if resolved_path is None:
        return None
    try:
        return os.path.relpath(resolved_path, input_dir)
    except ValueError:
        return resolved_path


def to_output_absolute_path(stored_path, output_dir):
    """Resolve a stored path inside the re-judged output directory for markdown export."""
    if stored_path is None:
        return None
    if os.path.isabs(stored_path):
        return stored_path
    return os.path.join(output_dir, stored_path)


# ---------------------------------------------------------------------------
# Re-judge helpers
# ---------------------------------------------------------------------------

def rejudge_attempt(attempt, patient_msg, report, judge_backend, judge_type, input_dir, project_root):
    """
    Re-compute judge_results for one attempt/candidate dict.
    Returns (judge_results, resolved_gen_image_path, resolved_prev_image_path).
    gen_image_path/prev_image_path are the resolved absolute/relative paths used.
    """
    gen_image_path_raw = attempt.get("gen_image_path")
    prev_image_path_raw = attempt.get("prev_image_path")
    edited_response = attempt.get("edited_response")

    gen_image_path = resolve_image_path(gen_image_path_raw, input_dir, project_root)
    prev_image_path = resolve_image_path(prev_image_path_raw, input_dir, project_root) if prev_image_path_raw else None

    if judge_type == "none":
        return None, gen_image_path, prev_image_path

    if gen_image_path is None:
        raise FileNotFoundError(
            f"Could not resolve gen_image_path: {gen_image_path_raw!r}. "
            f"Make sure the images are accessible or pass --project_root."
        )

    if edited_response is None:
        raise ValueError("edited_response is None; cannot re-judge this attempt.")

    if judge_type != "scoring":
        raise ValueError(f"Unsupported judge_type: {judge_type!r}")
    judge_results = judge_response_by_scoring(
        judge_backend, gen_image_path, edited_response, patient_msg, report
    )
    output_judgement(judge_results, mode="scoring")

    return judge_results, gen_image_path, prev_image_path


STRATEGY_CONFIG = {
    "bestOfN": {
        "pattern": "candidates_bestOfN_*.json",
        "history_key": "candidates",
        "markdown_format": "bestOfN",
    },
    "self_reflection": {
        "pattern": "self_reflection_process_*.json",
        "history_key": "self_reflection_history",
        "markdown_format": "self_reflection",
    },
    "hybrid_reflection": {
        "pattern": "hybrid_reflection_process_*.json",
        "history_key": "hybrid_reflection_history",
        "markdown_format": "hybrid",
    },
}


def infer_strategy(original_args, input_dir):
    strategy = original_args.get("_strategy")
    if strategy in STRATEGY_CONFIG:
        return strategy

    for candidate_strategy, config in STRATEGY_CONFIG.items():
        if glob.glob(os.path.join(input_dir, config["pattern"])):
            print(f"[WARN] args.json has no valid _strategy. Inferred strategy={candidate_strategy!r}.")
            return candidate_strategy

    raise ValueError(
        "Could not determine strategy. Expected args.json _strategy to be one of "
        f"{sorted(STRATEGY_CONFIG)} or matching process JSON files in {input_dir}."
    )


def extract_process_index(process_file):
    try:
        return int(Path(process_file).stem.split("_")[-1])
    except ValueError:
        return Path(process_file).stem


def get_patient_doctor_report(entry):
    conv = entry.get("conversation", [])
    patient_msg = conv[0] if len(conv) > 0 else ""
    doctor_msg = conv[1] if len(conv) > 1 else ""
    report = entry.get("medical_report", [])
    return patient_msg, doctor_msg, report


def normalize_top_level_image_path(entry, input_dir, project_root):
    top_img_raw = entry.get("generated_illustrative_image_path")
    if not top_img_raw:
        return
    resolved_top = resolve_image_path(top_img_raw, input_dir, project_root)
    if resolved_top:
        entry["generated_illustrative_image_path"] = to_gen_images_relative_path(resolved_top, input_dir)


def normalize_nested_candidate_paths(attempt, input_dir, project_root):
    for candidate in attempt.get("candidates", []):
        candidate_img_raw = candidate.get("gen_image_path")
        if candidate_img_raw:
            resolved_cand = resolve_image_path(candidate_img_raw, input_dir, project_root)
            if resolved_cand:
                candidate["gen_image_path"] = to_gen_images_relative_path(resolved_cand, input_dir)


def make_markdown_history(history, output_dir):
    md_history = copy.deepcopy(history)
    for md_attempt in md_history:
        if md_attempt.get("gen_image_path"):
            md_attempt["gen_image_path"] = to_output_absolute_path(md_attempt["gen_image_path"], output_dir)
        if md_attempt.get("prev_image_path"):
            md_attempt["prev_image_path"] = to_output_absolute_path(md_attempt["prev_image_path"], output_dir)
        for md_candidate in md_attempt.get("candidates", []):
            if md_candidate.get("gen_image_path"):
                md_candidate["gen_image_path"] = to_output_absolute_path(md_candidate["gen_image_path"], output_dir)
    return md_history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Re-run judgement on an existing bestOfN, self_reflection, or hybrid_reflection experiment folder."
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Path to the existing experiment results folder "
                             "(containing strategy-specific process JSON files).")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory where re-judged results are written. "
                             "Defaults to <parent_of_input_dir>/rejudged_<judge_backend>_<input_dir_name>.")
    parser.add_argument("--judge_backend_type", type=str, required=True,
                        choices=['gpt-5', 'gpt-5.1', 'gpt-5.2', 'gpt-5.4', 'gpt-5.5', 'together-qwen3.5-397b'],
                        help="Judge backend to use for re-judging.")
    parser.add_argument("--judge_type", type=str, default="scoring",
                        choices=["scoring", "none"],
                        help="Judge type to use. Defaults to scoring. Use 'none' to produce results with no judge.")
    parser.add_argument("--project_root", type=str, default=None,
                        help="Project root directory used to resolve relative image paths stored "
                             "in the JSON files. Falls back to CWD if not provided.")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        print(f"[ERROR] input_dir does not exist: {input_dir}")
        sys.exit(1)

    # ---- Load original args.json ----------------------------------------
    original_args_path = os.path.join(input_dir, "args.json")
    if not os.path.exists(original_args_path):
        print(f"[ERROR] args.json not found in {input_dir}")
        sys.exit(1)
    with open(original_args_path, "r", encoding="utf-8") as f:
        original_args = json.load(f)

    try:
        strategy = infer_strategy(original_args, input_dir)
    except ValueError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    print(f"[INFO] Strategy: {strategy}")

    judge_type = args.judge_type
    print(f"[INFO] Judge type: {judge_type}")

    judge_backend_type = args.judge_backend_type
    project_root = args.project_root

    # ---- Set up output directory -----------------------------------------
    if args.output_dir is not None:
        output_dir = os.path.abspath(args.output_dir)
    else:
        parent = os.path.dirname(input_dir)
        input_basename = os.path.basename(input_dir)
        output_dir = os.path.join(parent, f"rejudged_{judge_backend_type}_{input_basename}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    # Copy generated images so the re-judged directory remains self-contained.
    input_gen_images_dir = os.path.join(input_dir, "gen_images")
    output_gen_images_dir = os.path.join(output_dir, "gen_images")
    if os.path.isdir(input_gen_images_dir):
        shutil.copytree(input_gen_images_dir, output_gen_images_dir, dirs_exist_ok=True)
        print(f"[INFO] Copied gen_images to: {output_gen_images_dir}")
    else:
        print(f"[WARN] No gen_images directory found in input_dir: {input_gen_images_dir}")

    # ---- Initialize judge backend ----------------------------------------
    judge_backend = backend_factory(judge_backend_type) if judge_type is not None else None

    # ---- Find all process JSON files ------------------------------------
    strategy_config = STRATEGY_CONFIG[strategy]
    process_files = sorted(glob.glob(os.path.join(input_dir, strategy_config["pattern"])))
    if not process_files:
        print(f"[ERROR] No {strategy_config['pattern']} files found in {input_dir}")
        sys.exit(1)
    print(f"[INFO] Found {len(process_files)} process JSON file(s).")

    # ---- Find conversations JSON ----------------------------------------
    conversations_files = glob.glob(os.path.join(input_dir, "conversations_*.json"))
    if conversations_files:
        conversations_path = conversations_files[0]
        print(f"[INFO] Found conversations JSON: {os.path.basename(conversations_path)}")
    else:
        conversations_path = None
        print("[WARN] No conversations_*.json found. Will not produce aggregated conversations output.")

    # ---- Process each file ----------------------------------------------
    updated_entries = []

    for process_file in tqdm(process_files, desc=f"Re-judging {strategy} files"):
        idx = extract_process_index(process_file)
        process_basename = os.path.basename(process_file)
        process_stem = Path(process_file).stem

        with open(process_file, "r", encoding="utf-8") as f:
            entry = json.load(f)

        patient_msg, doctor_msg, report = get_patient_doctor_report(entry)

        history_key = strategy_config["history_key"]
        history = entry.get(history_key)
        if history is None:
            print(f"  [WARN] No {history_key} in {process_file}. Skipping.")
            updated_entries.append(entry)
            continue

        # Re-judge each attempt/candidate. Critic results and selection/rank are preserved.
        for item_pos, attempt in enumerate(history):
            attempt_num = attempt.get("attempt", attempt.get("id", item_pos))
            item_label = "candidate" if strategy == "bestOfN" else "attempt"
            print(f"  Re-judging entry #{idx}, {item_label} #{attempt_num} ...")
            try:
                judge_results, resolved_gen, resolved_prev = rejudge_attempt(
                    attempt, patient_msg, report, judge_backend, judge_type, input_dir, project_root
                )
                attempt["judge_results"] = judge_results
                if strategy != "bestOfN":
                    attempt["judge_type"] = judge_type
                if resolved_gen is not None:
                    attempt["gen_image_path"] = to_gen_images_relative_path(resolved_gen, input_dir)
                if resolved_prev is not None:
                    attempt["prev_image_path"] = to_gen_images_relative_path(resolved_prev, input_dir)
                normalize_nested_candidate_paths(attempt, input_dir, project_root)
            except Exception as e:
                print(f"  [ERROR] Failed to re-judge entry #{idx}, {item_label} #{attempt_num}: {e}")
                traceback.print_exc()
                sys.exit(1)

        normalize_top_level_image_path(entry, input_dir, project_root)

        # Save updated process JSON
        out_json_path = os.path.join(output_dir, process_basename)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)

        # Regenerate markdown
        md_path = os.path.join(output_dir, f"{process_stem}.md")
        md_assets_dir = os.path.join(output_dir, f"{process_stem}_assets")
        if os.path.isdir(md_assets_dir):
            shutil.rmtree(md_assets_dir)
        try:
            if strategy == "bestOfN":
                md_candidates = make_markdown_history(history, output_dir)
                save_results_to_markdown(
                    report,
                    md_candidates,
                    patient_msg,
                    doctor_msg,
                    save_path=md_path,
                    format=strategy_config["markdown_format"],
                )
            else:
                md_history = make_markdown_history(history, output_dir)
                logs = {
                    "history": md_history,
                    "critique_passed": entry.get("critique_passed"),
                    "best_attempt": entry.get("best_attempt"),
                }
                save_results_to_markdown(
                    report,
                    logs,
                    patient_msg,
                    doctor_msg,
                    save_path=md_path,
                    format=strategy_config["markdown_format"],
                )
        except Exception as e:
            print(f"  [WARN] Failed to generate markdown for entry #{idx}: {e}")
            traceback.print_exc()

        updated_entries.append(entry)

    # ---- Save aggregated conversations JSON ----------------------------
    if conversations_path is not None:
        original_conv_basename = os.path.basename(conversations_path)
        out_conv_path = os.path.join(output_dir, original_conv_basename)
        with open(out_conv_path, "w", encoding="utf-8") as f:
            json.dump(updated_entries, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Aggregated conversations JSON saved to: {out_conv_path}")

    # ---- Save updated args.json ----------------------------------------
    updated_args = dict(original_args)
    updated_args["output_dir"] = output_dir
    updated_args["judge_backend_type"] = judge_backend_type
    updated_args["judge_type"] = judge_type
    updated_args["_rejudge_input_dir"] = input_dir
    updated_args["_rejudge_output_dir"] = output_dir
    updated_args["_rejudge_command_line"] = " ".join(sys.argv)
    out_args_path = os.path.join(output_dir, "args.json")
    with open(out_args_path, "w", encoding="utf-8") as f:
        json.dump(updated_args, f, indent=2)
    print(f"[INFO] Updated args.json saved to: {out_args_path}")

    print(f"\n[DONE] Re-judged results written to: {output_dir}")


if __name__ == "__main__":
    main()
